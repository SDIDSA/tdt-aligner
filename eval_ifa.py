"""Word-boundary accuracy on the IFA corpus (Dutch, hand-segmented, GPL).

Reference: the hand-segmented WORDS tier of each sentence's .phoneme TextGrid.
Connected speech only: read text (FT/VT), retold (FR/VR), informal (VI), and sentences
(FS/VS/PS). Word, syllable and pronunciation lists are left out. Audio: head-mounted mic.

Systems:
  tdt_viterbi  - our TDT forced aligner on Parakeet-TDT v3 (multilingual, covers Dutch)
  tdt_nodur    - ablation: duration log-probs ignored
  tdt_greedy   - NeMo's own TDT decoding timestamps, scored on words matching the reference
  mms_ctc      - CTC Viterbi on the multilingual MMS-300m forced-alignment model (character CTC)

    python eval_ifa.py --limit 100
    python eval_ifa.py
    python eval_ifa.py --summarize-only
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import torch

from align import SAMPLE_RATE, frame_shift_seconds, load_model, model_durations
from ctc_viterbi import ctc_forced_align
from eval_librispeech import summarize, tdt_greedy, tdt_word_times, word_errors

IFA = Path(__file__).parent / "data" / "ifa"
STYLES = ("FT", "FR", "VT", "VR", "VI", "FS", "VS", "PS")
MMS = "MahmoudAshraf/mms-300m-1130-forced-aligner"


def read_words(path: Path):
    """Hand-segmented words from the WORDS tier: [{'word', 'start', 'end'}], silences dropped."""
    text = path.read_text(encoding="latin-1")
    tier = text.split('"WORDS"', 1)[1].split('"IntervalTier"', 1)[0]
    # short TextGrid: after the header (xmin, xmax, n) come triples xmin, xmax, "label"
    triples = re.findall(r'([0-9.]+)\s*\n\s*([0-9.]+)\s*\n\s*"([^"]*)"', tier)
    words = []
    for a, b, lab in triples:
        w = lab.split("__", 1)[0]
        w = w.replace("''", "'").replace("=", "")
        w = re.sub(r"\*[a-z]$", "", w)       # *v foreign word, *a etc. markers
        if not w or w in ("*", "#") or "*" in w:
            continue
        words.append({"word": w, "start": float(a), "end": float(b)})
    return words


def find_items(audio_root: Path):
    """Pair each connected-speech label file with its audio file."""
    audio = {}
    for p in audio_root.rglob("*"):
        if p.suffix.lower() in (".wav", ".aifc", ".aiff", ".aif", ".flac"):
            audio[p.stem.split("_")[0].upper()] = p
    items, missing = [], 0
    for lab in sorted(glob.glob(str(IFA / "labels" / "sentences" / "*" / "phoneme" / "*.phoneme"))):
        code = os.path.basename(lab).split(".")[0].split("_")[0]
        m = re.match(r"^[FM]\d+[A-Z]\d([A-Z]{2})", code)
        if not m or m.group(1) not in STYLES:
            continue
        a = audio.get(code.upper())
        if a is None:
            missing += 1
            continue
        ref = read_words(Path(lab))
        if ref:
            items.append({"id": code, "style": m.group(1), "audio": a, "ref": ref})
    return items, missing


def sentence_case(words):
    s = " ".join(words)
    return s[:1].upper() + s[1:]


# ---------------- MMS character-CTC baseline ----------------

def load_mms(device):
    from huggingface_hub import hf_hub_download
    from transformers import AutoFeatureExtractor, Wav2Vec2ForCTC

    fe = AutoFeatureExtractor.from_pretrained(MMS)
    model = Wav2Vec2ForCTC.from_pretrained(MMS).to(device).eval()
    vocab = json.loads(Path(hf_hub_download(MMS, "vocab.json")).read_text(encoding="utf-8"))
    return fe, model, vocab


def romanize(word, vocab):
    w = unicodedata.normalize("NFKD", word.lower())
    return [vocab[c] for c in w if c in vocab and c not in ("<blank>", "<pad>", "</s>", "<unk>")]


@torch.inference_mode()
def mms_word_times(mms, audio, words, device):
    fe, model, vocab = mms
    x = fe(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(device)
    lp = torch.log_softmax(model(x).logits[0].float(), -1).double().cpu().numpy()
    shift = len(audio) / SAMPLE_RATE / lp.shape[0]          # ~20 ms
    ids, owner = [], []
    for i, w in enumerate(words):
        t = romanize(w, vocab)
        ids += t
        owner += [i] * len(t)
    _, starts, ends = ctc_forced_align(lp, ids, blank=vocab["<blank>"])
    out = []
    for i, w in enumerate(words):
        idx = [k for k, o in enumerate(owner) if o == i]
        if not idx:
            continue
        out.append({"word": w, "start": starts[idx[0]] * shift, "end": ends[idx[-1]] * shift})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tdt-model", default="nvidia/parakeet-tdt-0.6b-v3")
    ap.add_argument("--out", default="outputs/ifa")
    ap.add_argument("--systems", default="viterbi,greedy,mms",
                    help="comma list of: viterbi (tdt_viterbi + tdt_nodur), greedy (tdt_greedy), mms (mms_ctc)")
    ap.add_argument("--greedy-batch", type=int, default=4)
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    systems = set(args.systems.split(","))

    def save(group, records, totals, failures, seconds, n_items):
        """Each group is written as soon as it finishes, so a later stage cannot lose it."""
        with (out / f"{group}.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out / f"{group}.meta.json").write_text(json.dumps(
            {"totals": totals, "failures": failures, "seconds": seconds, "items": n_items}, indent=2), encoding="utf-8")
        print(f"[{group}] saved: {seconds:.0f} s, failures {len(failures)}", flush=True)

    if not args.summarize_only:
        items, missing = find_items(IFA / "audio")
        if args.limit:
            rng = np.random.default_rng(0)
            items = [items[i] for i in sorted(rng.choice(len(items), min(args.limit, len(items)), replace=False))]
        print(f"{len(items)} items ({missing} label files without audio), {sum(len(i['ref']) for i in items)} words")
        audios = [librosa.load(str(i["audio"]), sr=SAMPLE_RATE, mono=True)[0] for i in items]

        def collect(system, item, hyp, records, totals):
            rec, n = word_errors(system, item["id"], item["ref"], hyp)
            for r in rec:
                r["style"] = item["style"]
            records.extend(rec)
            totals[system] = totals.get(system, 0) + n

        if systems & {"viterbi", "greedy"}:
            tdt = load_model(args.tdt_model, args.device)
            durations, shift = model_durations(tdt), frame_shift_seconds(tdt)

        if "viterbi" in systems:
            records, totals, failures = [], {}, []
            t0 = time.perf_counter()
            for k, (it, a) in enumerate(zip(items, audios)):
                words = [w["word"] for w in it["ref"]]
                try:
                    res = tdt_word_times(tdt, a, sentence_case(words), args.device, durations, shift,
                                         ignore_durations=True)
                    for name, hyp in res.items():
                        collect(name, it, hyp, records, totals)
                except Exception as e:
                    failures.append((it["id"], repr(e)))
                    for name in ("tdt_viterbi", "tdt_nodur"):
                        totals[name] = totals.get(name, 0) + len(it["ref"])
                if (k + 1) % 250 == 0:
                    print(f"  tdt viterbi {k + 1}/{len(items)}  {time.perf_counter() - t0:.0f} s", flush=True)
            save("viterbi", records, totals, failures, time.perf_counter() - t0, len(items))
            torch.cuda.empty_cache()

        if "greedy" in systems:
            # NeMo's CUDA-graph greedy TDT decoder hit "illegal memory access" on this set
            # (NeMo 3.0, RTX 3060 Ti); the plain decoder gives the same hypotheses.
            from omegaconf import open_dict
            dec = tdt.cfg.decoding
            with open_dict(dec):
                dec.greedy.use_cuda_graph_decoder = False
            tdt.change_decoding_strategy(dec)
            records, totals = [], {}
            t0 = time.perf_counter()
            step = 200
            for a in range(0, len(items), step):
                hyps = tdt_greedy(tdt, audios[a:a + step], batch_size=args.greedy_batch)
                for it, hyp in zip(items[a:a + step], hyps):
                    collect("tdt_greedy", it, hyp, records, totals)
                torch.cuda.empty_cache()
                print(f"  tdt greedy {min(a + step, len(items))}/{len(items)}  {time.perf_counter() - t0:.0f} s",
                      flush=True)
            save("greedy", records, totals, [], time.perf_counter() - t0, len(items))

        if systems & {"viterbi", "greedy"}:
            del tdt
            torch.cuda.empty_cache()

        if "mms" in systems:
            mms = load_mms(args.device)
            records, totals, failures = [], {}, []
            t0 = time.perf_counter()
            for it, a in zip(items, audios):
                try:
                    collect("mms_ctc", it, mms_word_times(mms, a, [w["word"] for w in it["ref"]], args.device),
                            records, totals)
                except Exception as e:
                    failures.append((it["id"], repr(e)))
                    totals["mms_ctc"] = totals.get("mms_ctc", 0) + len(it["ref"])
            save("mms", records, totals, failures, time.perf_counter() - t0, len(items))

    records, totals = [], {}
    for group in ("viterbi", "greedy", "mms"):
        if (out / f"{group}.jsonl").exists():
            records += [json.loads(l) for l in (out / f"{group}.jsonl").open(encoding="utf-8")]
            totals.update(json.loads((out / f"{group}.meta.json").read_text(encoding="utf-8"))["totals"])
    summary, table = summarize(records, totals)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
