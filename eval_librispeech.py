"""Word-boundary accuracy on LibriSpeech test-clean against MFA alignments.

Systems:
  tdt_viterbi  - our TDT forced aligner (tdt_viterbi.py) on Parakeet-TDT
  tdt_nodur    - ablation: same, with duration log-probs ignored (all durations equally likely)
  ctc_viterbi  - CTC forced alignment (NFA-style) on Parakeet-CTC
  tdt_greedy   - NeMo's own TDT decoding timestamps, scored on words matching the reference

    python eval_librispeech.py --limit 200            # quick run
    python eval_librispeech.py                         # all usable utterances
    python eval_librispeech.py --summarize-only        # recompute the table from the jsonl

Reference: MFA word alignments (Lugosch), via the gilkeyio/librispeech-alignments dataset.
Utterances whose MFA word list differs from the transcript are skipped.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import io
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from ctc_viterbi import ctc_forced_align
from tdt_viterbi import tdt_forced_align, words_from_tokens
from align import frame_shift_seconds, load_model, model_durations, tdt_logprobs, SAMPLE_RATE

DATASET = "gilkeyio/librispeech-alignments"
PARQUET = "data/test_clean-00000-of-00001.parquet"


def load_rows(limit: int | None):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, PARQUET, repo_type="dataset")
    table = pq.read_table(path, columns=["id", "audio", "transcript", "words"])
    rows = []
    for i in range(table.num_rows):
        r = table.slice(i, 1).to_pylist()[0]
        ref = [w for w in r["words"] if w["word"].strip()]
        if [w["word"] for w in ref] != r["transcript"].split():
            continue
        rows.append({"id": r["id"], "audio": r["audio"]["bytes"], "text": r["transcript"], "ref": ref})
        if limit and len(rows) >= limit:
            break
    return rows


def decode(audio_bytes: bytes) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    assert sr == SAMPLE_RATE, sr
    return audio


def norm(w: str) -> str:
    return "".join(c for c in w.lower() if c.isalnum() or c == "'")


def word_errors(system: str, utt: str, ref, hyp):
    """Match hyp words to ref words (by normalised text, in order) and return error records."""
    rw, hw = [norm(w["word"]) for w in ref], [norm(w["word"]) for w in hyp]
    out = []
    sm = difflib.SequenceMatcher(a=rw, b=hw, autojunk=False)
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            r, h = ref[block.a + k], hyp[block.b + k]
            out.append({"system": system, "utt": utt, "word": r["word"],
                        "ref_start": r["start"], "ref_end": r["end"],
                        "start_err": h["start"] - r["start"], "end_err": h["end"] - r["end"]})
    return out, len(ref)


@torch.inference_mode()
def ctc_word_times(model, audio, text, device):
    sig = torch.tensor(audio, device=device)[None]
    lp, lp_len, _ = model.forward(input_signal=sig, input_signal_length=torch.tensor([sig.shape[1]], device=device))
    lp = torch.log_softmax(lp[0, : int(lp_len[0])].float(), -1).double().cpu().numpy()
    ids = model.tokenizer.text_to_ids(text)
    pieces = model.tokenizer.ids_to_tokens(ids)
    blank = lp.shape[1] - 1
    _, starts, ends = ctc_forced_align(lp, ids, blank)
    shift = frame_shift_seconds(model)
    words = []
    for i, p in enumerate(pieces):
        if p.startswith("▁") or not words:
            words.append({"word": p.lstrip("▁"), "s": starts[i], "e": ends[i]})
        else:
            words[-1]["word"] += p
            words[-1]["e"] = ends[i]
    return [{"word": w["word"], "start": float(w["s"]) * shift, "end": float(w["e"]) * shift} for w in words]


def tdt_word_times(model, audio, text, device, durations, shift, ignore_durations=False):
    ids = model.tokenizer.text_to_ids(text)
    pieces = model.tokenizer.ids_to_tokens(ids)
    tok_lp, blank_lp, dur_lp = tdt_logprobs(model, audio, ids, durations, device)
    out = {}
    ali = tdt_forced_align(tok_lp, blank_lp, dur_lp, durations)
    out["tdt_viterbi"] = words_from_tokens(pieces, ali.token_frames, ali.token_durations, shift)
    if ignore_durations:
        ali0 = tdt_forced_align(tok_lp, blank_lp, np.zeros_like(dur_lp), durations)
        out["tdt_nodur"] = words_from_tokens(pieces, ali0.token_frames, ali0.token_durations, shift)
    return out


def tdt_greedy(model, audios, batch_size=16):
    hyps = model.transcribe(audios, batch_size=batch_size, timestamps=True, verbose=False)
    return [[{"word": w["word"], "start": float(w["start"]), "end": float(w["end"])} for w in h.timestamp["word"]]
            for h in hyps]


def summarize(records, totals):
    systems = sorted({r["system"] for r in records})
    lines = ["| System | Words scored | Start MAE (ms) | Start median | Start bias | End MAE (ms) | End bias | "
             "Boundaries <= 20 ms | <= 50 ms | <= 100 ms |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    summary = {}
    for s in systems:
        rs = [r for r in records if r["system"] == s]
        st = np.array([r["start_err"] for r in rs]) * 1000
        en = np.array([r["end_err"] for r in rs]) * 1000
        both = np.abs(np.concatenate([st, en]))
        row = {
            "words": len(rs), "of": totals.get(s, 0),
            "start_mae": float(np.mean(np.abs(st))), "start_median": float(np.median(np.abs(st))),
            "start_bias": float(np.mean(st)), "end_mae": float(np.mean(np.abs(en))), "end_bias": float(np.mean(en)),
            "within20": float(np.mean(both <= 20) * 100), "within50": float(np.mean(both <= 50) * 100),
            "within100": float(np.mean(both <= 100) * 100),
        }
        summary[s] = row
        lines.append(f"| {s} | {row['words']}/{row['of']} | {row['start_mae']:.1f} | {row['start_median']:.1f} | "
                     f"{row['start_bias']:+.1f} | {row['end_mae']:.1f} | {row['end_bias']:+.1f} | "
                     f"{row['within20']:.1f}% | {row['within50']:.1f}% | {row['within100']:.1f}% |")
    return summary, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tdt-model", default="nvidia/parakeet-tdt-0.6b-v3")
    ap.add_argument("--ctc-model", default="nvidia/parakeet-ctc-0.6b")
    ap.add_argument("--casing", choices=["lower", "sentence"], default="sentence",
                    help="TDT v3 is cased; 'sentence' capitalises the first letter and 'i' (LibriSpeech is lower-case)")
    ap.add_argument("--out", default="outputs/librispeech_test_clean")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec_path, tot_path = out / "word_errors.jsonl", out / "totals.json"

    if not args.summarize_only:
        rows = load_rows(args.limit)
        print(f"{len(rows)} utterances, {sum(len(r['ref']) for r in rows)} reference words")
        audios = [decode(r["audio"]) for r in rows]
        records, totals, failures = [], {}, {}

        def add(system, utt, ref, hyp):
            rec, n = word_errors(system, utt, ref, hyp)
            records.extend(rec)
            totals[system] = totals.get(system, 0) + n

        def tdt_text(t):
            if args.casing == "lower":
                return t
            words = ["I" if w == "i" else w for w in t.split()]
            return " ".join(words)[:1].upper() + " ".join(words)[1:]

        # --- TDT model: Viterbi (+ no-duration ablation) and greedy timestamps
        tdt = load_model(args.tdt_model, args.device)
        durations, shift = model_durations(tdt), frame_shift_seconds(tdt)
        t0 = time.perf_counter()
        for i, (r, a) in enumerate(zip(rows, audios)):
            try:
                res = tdt_word_times(tdt, a, tdt_text(r["text"]), args.device, durations, shift, ignore_durations=True)
                for sysname, hyp in res.items():
                    add(sysname, r["id"], r["ref"], hyp)
            except Exception as e:
                failures.setdefault("tdt_viterbi", []).append((r["id"], repr(e)))
                totals["tdt_viterbi"] = totals.get("tdt_viterbi", 0) + len(r["ref"])
            if (i + 1) % 100 == 0:
                print(f"  tdt viterbi {i + 1}/{len(rows)}  {time.perf_counter() - t0:.0f} s", flush=True)
        t_tdt = time.perf_counter() - t0
        t0 = time.perf_counter()
        for r, hyp in zip(rows, tdt_greedy(tdt, audios)):
            add("tdt_greedy", r["id"], r["ref"], hyp)
        t_greedy = time.perf_counter() - t0
        del tdt
        torch.cuda.empty_cache()

        # --- CTC model: NFA-style Viterbi
        ctc = load_model(args.ctc_model, args.device)
        t0 = time.perf_counter()
        for i, (r, a) in enumerate(zip(rows, audios)):
            try:
                add("ctc_viterbi", r["id"], r["ref"], ctc_word_times(ctc, a, r["text"], args.device))
            except Exception as e:
                failures.setdefault("ctc_viterbi", []).append((r["id"], repr(e)))
                totals["ctc_viterbi"] = totals.get("ctc_viterbi", 0) + len(r["ref"])
        t_ctc = time.perf_counter() - t0

        with rec_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        meta = {"totals": totals, "failures": failures, "utterances": len(rows),
                "seconds": {"tdt_viterbi+nodur": t_tdt, "tdt_greedy": t_greedy, "ctc_viterbi": t_ctc},
                "audio_hours": sum(len(a) for a in audios) / SAMPLE_RATE / 3600,
                "tdt_model": args.tdt_model, "ctc_model": args.ctc_model, "casing": args.casing}
        tot_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in meta.items() if k != "failures"}, indent=2))
        print("failures:", {k: len(v) for k, v in failures.items()})

    records = [json.loads(l) for l in rec_path.open(encoding="utf-8")]
    meta = json.loads(tot_path.read_text(encoding="utf-8"))
    summary, table = summarize(records, meta["totals"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
