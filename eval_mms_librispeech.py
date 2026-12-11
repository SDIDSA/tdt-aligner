"""MMS character-CTC baseline on LibriSpeech test-clean (same utterances as eval_librispeech.py).

Gives one CTC model scored on both corpora (MMS is also the IFA baseline).
Writes outputs/librispeech_test_clean/mms_word_errors.jsonl and prints raw and bias-corrected scores
(2-fold by utterance, as in the LibriSpeech offset table).

    python eval_mms_librispeech.py
"""

import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from eval_ifa import load_mms, mms_word_times
from eval_librispeech import decode, load_rows, word_errors

OUT = Path("outputs/librispeech_test_clean")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_rows(None)
    mms = load_mms(device)
    records, total, failures = [], 0, []
    t0 = time.perf_counter()
    for r in rows:
        words = r["text"].split()
        total += len(r["ref"])
        try:
            rec, _ = word_errors("mms_ctc", r["id"], r["ref"], mms_word_times(mms, decode(r["audio"]), words, device))
            records.extend(rec)
        except Exception as e:
            failures.append((r["id"], repr(e)))
    secs = time.perf_counter() - t0
    with (OUT / "mms_word_errors.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    st = np.array([x["start_err"] for x in records]) * 1000
    en = np.array([x["end_err"] for x in records]) * 1000
    fold = np.array([zlib.crc32(x["utt"].encode()) % 2 for x in records])
    cs, ce = st.copy(), en.copy()
    for k in (0, 1):
        tr, te = fold != k, fold == k
        cs[te] = st[te] - np.median(st[tr])
        ce[te] = en[te] - np.median(en[tr])
    both = np.abs(np.concatenate([cs, ce]))
    line = (f"| mms_ctc | {len(records)}/{total} | start raw {np.abs(st).mean():.1f} (bias {st.mean():+.1f}) | "
            f"start corrected {np.abs(cs).mean():.1f} | end raw {np.abs(en).mean():.1f} | "
            f"end corrected {np.abs(ce).mean():.1f} | within 50 ms corrected {np.mean(both <= 50) * 100:.1f}% |")
    (OUT / "mms_summary.md").write_text(line + f"\nseconds {secs:.0f}, failures {len(failures)}\n", encoding="utf-8")
    print(line)
    print(f"seconds {secs:.0f}, failures {len(failures)}")


if __name__ == "__main__":
    main()
