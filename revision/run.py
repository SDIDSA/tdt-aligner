"""Revision experiments: one forward pass per utterance, every boundary read-out from it.

    python run.py --model v3 --set ls          # also: --set ifa
    python run.py --model hybrid110 --set ls   # TDT head and CTC head of one encoder
    python run.py --model v3 --set ls --limit 3 --device cpu     # smoke test

Writes outputs/<model>_<set>.jsonl (one record per system and word) and .meta.json.
Run from this folder.
"""
import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import librosa
import numpy as np
import torch

from align import SAMPLE_RATE, frame_shift_seconds, load_model, model_durations, tdt_logprobs
from eval_librispeech import DATASET, PARQUET, ctc_word_times, decode, tdt_greedy, word_errors
from tdt_viterbi import tdt_forced_align
from posterior import token_posteriors

MODELS = {"v3": "nvidia/parakeet-tdt-0.6b-v3", "v2": "nvidia/parakeet-tdt-0.6b-v2",
          "tdt1b": "nvidia/parakeet-tdt-1.1b", "hybrid110": "nvidia/parakeet-tdt_ctc-110m"}


def load(name, device):
    """Weights are read into main memory first and moved once: reading them straight onto the
    card holds them twice. The cap makes torch free its cache instead of letting Windows
    spill into shared memory."""
    model = load_model(name, "cpu")
    if device != "cpu":
        torch.cuda.set_per_process_memory_fraction(0.85)
        model = model.to(device)
        torch.cuda.empty_cache()
    return model


def librispeech(limit):
    """All 2,620 test-clean utterances; `dropped` marks the 193 whose MFA words differ."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    table = pq.read_table(hf_hub_download(DATASET, PARQUET, repo_type="dataset"), columns=["id", "audio", "transcript", "words"])
    for i in range(table.num_rows if limit is None else limit):
        r = table.slice(i, 1).to_pylist()[0]
        ref = [w for w in r["words"] if w["word"].strip()]
        words = r["transcript"].split()
        yield {"id": r["id"], "audio": decode(r["audio"]["bytes"]), "words": words, "ref": ref,
               "dropped": [w["word"] for w in ref] != words, "style": None}


def ifa(limit):
    cwd = os.getcwd()
    os.chdir(ROOT)
    from eval_ifa import IFA, find_items

    items, _ = find_items(IFA / "audio")
    os.chdir(cwd)
    for it in items[:limit]:
        yield {"id": it["id"], "audio": librosa.load(str(it["audio"]), sr=SAMPLE_RATE, mono=True)[0],
               "words": [w["word"] for w in it["ref"]], "ref": it["ref"], "dropped": False, "style": it["style"]}


def cased(model, words, language_is_english):
    """In the model's own writing: sentence case where its vocabulary has capitals."""
    capitals = any(c.isupper() for p in model.tokenizer.ids_to_tokens(list(range(model.tokenizer.vocab_size))) if not p.startswith("<") for c in p)
    if not capitals:
        return " ".join(w.lower() for w in words)
    if language_is_english:
        words = ["I" if w.lower() == "i" else w.lower() for w in words]
    s = " ".join(words)
    return s[:1].upper() + s[1:]


def word_groups(pieces):
    groups = []
    for i, p in enumerate(pieces):
        if p.startswith("▁") or not groups:
            groups.append([p.lstrip("▁"), i, i])
        else:
            groups[-1][0] += p
            groups[-1][2] = i
    return groups


def capped(starts, ends):
    """The paper's end rule: at least one frame, not past the next word's start."""
    out = [max(e, s + 1) for s, e in zip(starts, ends)]
    for j in range(len(out) - 1):
        out[j] = max(min(out[j], starts[j + 1]), starts[j])
    return out


def readouts(pieces, tok_lp, blank_lp, dur_lp, durations, shift):
    """Word times under every boundary definition, and what is known about each word."""
    ali = tdt_forced_align(tok_lp, blank_lp, dur_lp, durations)
    flat = tdt_forced_align(tok_lp, blank_lp, np.zeros_like(dur_lp), durations)
    post = token_posteriors(tok_lp, blank_lp, dur_lp, durations)
    T, U = tok_lp.shape
    t, d = np.arange(T), np.array(durations)
    leave = post.sum(2)                                          # (T, U) departure frame
    land = np.zeros((T + len(d), U))
    for k, dk in enumerate(durations):
        land[dk:T + dk] += post[:, :, k]
    mean_leave, mean_land = t @ leave, np.arange(len(land)) @ land
    median_leave = (np.cumsum(leave, 0) < 0.5 * leave.sum(0)).sum(0)
    spread = np.sqrt(np.maximum((t[:, None] ** 2 * leave).sum(0) - mean_leave ** 2, 0))

    groups = word_groups(pieces)
    first = np.array([g[1] for g in groups])
    last = np.array([g[2] for g in groups])
    f, dur = ali.token_frames, ali.token_durations
    start = {"departure": f[first], "landing": f[first] + dur[first], "middle": f[first] + dur[first] / 2,
             "post_mean": mean_leave[first], "post_median": median_leave[first],
             "nodur": flat.token_frames[first]}
    end = {"departure": f[last] + dur[last], "landing": f[last] + dur[last], "middle": f[last] + dur[last],
           "post_mean": mean_land[last], "post_median": mean_land[last],
           "nodur": flat.token_frames[last] + flat.token_durations[last]}
    # A second end rule: one frame after the last token leaves.
    start["end_next_frame"], end["end_next_frame"] = start["departure"], f[last] + 1
    out = {}
    for name in start:
        ends = capped(list(start[name]), list(end[name]))
        out[name] = [{"word": g[0], "start": float(s) * shift, "end": float(e) * shift} for g, s, e in zip(groups, start[name], ends)]
    info = [{"first_duration": int(dur[g[1]]), "spread_ms": float(spread[g[1]] * shift * 1000)} for g in groups]
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--set", choices=["ls", "ifa"], required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = load(MODELS[args.model], args.device)
    durations, shift = model_durations(model), frame_shift_seconds(model)
    hybrid = args.model == "hybrid110"
    rows = list((librispeech if args.set == "ls" else ifa)(args.limit))
    english = args.set == "ls"
    records, failures, seconds = [], [], {"logprobs": 0.0, "readouts": 0.0, "ctc": 0.0}

    def add(system, row, hyp, info=None):
        found, _ = word_errors(system, row["id"], row["ref"], hyp)
        by_start = {round(h["start"], 4): i for i, h in enumerate(hyp)}
        for r in found:
            r["style"], r["dropped"] = row["style"], row["dropped"]
            if info:
                r.update(info[by_start[round(r["ref_start"] + r["start_err"], 4)]])
            records.append(r)

    for n, row in enumerate(rows):
        text = cased(model, row["words"], english)
        try:
            ids = model.tokenizer.text_to_ids(text)
            pieces = model.tokenizer.ids_to_tokens(ids)
            t0 = time.perf_counter()
            tok, blank, dur = tdt_logprobs(model, row["audio"], ids, durations, args.device)
            t1 = time.perf_counter()
            out, info = readouts(pieces, tok, blank, dur, durations, shift)
            t2 = time.perf_counter()
            seconds["logprobs"] += t1 - t0
            seconds["readouts"] += t2 - t1
            for name, hyp in out.items():
                add("tdt:" + name, row, hyp, info if name == "departure" else None)
            if hybrid:
                add("ctc_head", row, ctc_head(model, row["audio"], text, args.device, shift))
                seconds["ctc"] += time.perf_counter() - t2
        except Exception as e:
            failures.append((row["id"], repr(e)))
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(rows)} {seconds}", flush=True)

    greedy_rows = rows
    if args.set == "ifa":                       # NeMo's CUDA-graph decoder crashes on this set
        from omegaconf import open_dict
        dec = model.cfg.decoding
        with open_dict(dec):
            dec.greedy.use_cuda_graph_decoder = False
        model.change_decoding_strategy(dec)
    t0 = time.perf_counter()
    for a in range(0, len(greedy_rows), 200):
        part = greedy_rows[a:a + 200]
        hyps = tdt_greedy(model, [r["audio"] for r in part], batch_size=4)
        if hybrid and hyps is None:
            break
        for row, hyp in zip(part, hyps):
            add("tdt:decoding", row, hyp)
    seconds["decoding"] = time.perf_counter() - t0

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    name = f"{args.model}_{args.set}" + ("_smoke" if args.limit else "")
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / f"{name}.meta.json").write_text(json.dumps(
        {"model": MODELS[args.model], "utterances": len(rows), "failures": failures, "seconds": seconds,
         "audio_hours": sum(len(r["audio"]) for r in rows) / SAMPLE_RATE / 3600}, indent=2), encoding="utf-8")
    print(name, len(records), "records,", len(failures), "failures", seconds)


@torch.inference_mode()
def ctc_head(model, audio, text, device, shift):
    """CTC Viterbi with the hybrid model's own CTC decoder, on the same encoder output."""
    from ctc_viterbi import ctc_forced_align

    sig = torch.tensor(audio, dtype=torch.float32, device=device)[None]
    feats, flen = model.preprocessor(input_signal=sig, length=torch.tensor([sig.shape[1]], device=device))
    enc, elen = model.encoder(audio_signal=feats, length=flen)
    lp = torch.log_softmax(model.ctc_decoder(encoder_output=enc)[0, : int(elen[0])].float(), -1).double().cpu().numpy()
    ids = model.tokenizer.text_to_ids(text)
    _, starts, ends = ctc_forced_align(lp, ids, lp.shape[1] - 1)
    return [{"word": w, "start": float(starts[a]) * shift, "end": float(ends[b]) * shift}
            for w, a, b in word_groups(model.tokenizer.ids_to_tokens(ids))]


if __name__ == "__main__":
    main()
