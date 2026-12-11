"""The CTC baselines on the 193 LibriSpeech utterances the paper left out."""
import json
import sys

from run import librispeech, ROOT, load, ctc_word_times, word_errors, torch
sys.path.insert(0, str(ROOT))
from eval_ifa import load_mms, mms_word_times

device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
rows = [r for r in librispeech(limit) if r["dropped"]]
records = []
ctc = load("nvidia/parakeet-ctc-0.6b", device)
for r in rows:
    records += word_errors("ctc_viterbi", r["id"], r["ref"], ctc_word_times(ctc, r["audio"], " ".join(r["words"]), device))[0]
del ctc
torch.cuda.empty_cache()
mms = load_mms(device)
for r in rows:
    records += word_errors("mms_ctc", r["id"], r["ref"], mms_word_times(mms, r["audio"], r["words"], device))[0]
with open("outputs/baselines_dropped.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps({**x, "dropped": True}) + "\n" for x in records)
print(len(rows), "utterances,", len(records), "records")
