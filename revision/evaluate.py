"""Tables for the revision, from outputs/ and the published results in ../outputs/.

Offsets are the median error of the other fold: two folds of utterances on LibriSpeech and of
speakers on IFA, as in the paper. A share "within x ms" counts errors equal to x.
Intervals are 95% percentile bootstraps over utterances (IFA: also over speakers).
"""
import json
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OLD = HERE.parent / "outputs"
DRAWS = 10000


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def systems(records):
    out = {}
    for r in records:
        out.setdefault(r["system"], []).append(r)
    return out


def corrected(rows, field, key):
    """Offset-corrected errors in ms, and the offset of each fold."""
    e = np.array([r[field] for r in rows]) * 1000
    fold = np.array([zlib.crc32(key(r["utt"]).encode()) % 2 for r in rows])
    out = e.copy()
    for k in (0, 1):
        out[fold == k] -= np.median(e[fold != k])
    return out


class Set:
    def __init__(self, name, by_system, key):
        self.name, self.by, self.key = name, by_system, key
        self.utts = sorted({r["utt"] for rows in by_system.values() for r in rows})
        self.index = {u: i for i, u in enumerate(self.utts)}
        rng = np.random.default_rng(0)
        self.draws = rng.integers(0, len(self.utts), (DRAWS, len(self.utts)))
        self.cache = {}

    def totals(self, system, field):
        """Per utterance: sum of absolute corrected errors, and number of words."""
        if (system, field) not in self.cache:
            rows = self.by[system]
            err = np.abs(corrected(rows, field, self.key))
            at = [self.index[r["utt"]] for r in rows]
            s = np.bincount(at, weights=err, minlength=len(self.utts))
            n = np.bincount(at, minlength=len(self.utts)).astype(float)
            sums, counts = s[self.draws].sum(1), n[self.draws].sum(1)
            self.cache[system, field] = (err, sums / counts)
        return self.cache[system, field]

    def row(self, system):
        out = {"words": len(self.by[system])}
        both = []
        for field in ("start_err", "end_err"):
            err, boot = self.totals(system, field)
            both.append(err)
            raw = np.array([r[field] for r in self.by[system]]) * 1000
            k = field.split("_")[0]
            out[k] = round(float(err.mean()), 2)
            out[k + "_ci"] = np.round(np.percentile(boot, [2.5, 97.5]), 2).tolist()
            out[k + "_raw"] = round(float(np.abs(raw).mean()), 2)
            out[k + "_bias"] = round(float(raw.mean()), 2)
        both = np.concatenate(both)
        for ms in (50, 100):
            out[f"within{ms}"] = round(float((both <= ms + 1e-6).mean() * 100), 2)
        return out

    def ratio(self, a, b, field="start_err"):
        x, bx = self.totals(a, field)
        y, by = self.totals(b, field)
        return [round(float(x.mean() / y.mean()), 3), np.round(np.percentile(bx / by, [2.5, 97.5]), 3).tolist()]


def context(rows, key):
    """Start error by what comes before the word."""
    c = corrected(rows, "start_err", key)
    gap, prev = [], None
    for r in rows:
        gap.append(np.inf if prev is None or prev["utt"] != r["utt"] else r["ref_start"] - prev["ref_end"])
        prev = r
    gap = np.array(gap)
    groups = {"first word": np.isinf(gap), "after a pause": (gap >= 0.1) & np.isfinite(gap), "no pause": gap < 0.02}
    out = {k: {"words": int(m.sum()), "mae": round(float(np.abs(c[m]).mean()), 1), "signed": round(float(c[m].mean()), 1),
               "share_of_error": round(float(np.abs(c[m]).sum() / np.abs(c).sum()), 3)} for k, m in groups.items()}
    if "spread_ms" in rows[0]:
        spread = np.array([r["spread_ms"] for r in rows])
        edges = np.quantile(spread, [0, 0.25, 0.5, 0.75, 1])
        out["mae by posterior spread quartile"] = [round(float(np.abs(c[(spread >= a) & (spread <= b)]).mean()), 1) for a, b in zip(edges, edges[1:])]
        out["median posterior spread ms"] = round(float(np.median(spread)), 1)
    return out


def main():
    report = {}
    old_ls = load(OLD / "librispeech_test_clean/word_errors.jsonl") + load(OLD / "librispeech_test_clean/mms_word_errors.jsonl")
    old_ifa = sum((load(OLD / f"ifa/{g}.jsonl") for g in ("viterbi", "greedy", "mms")), [])
    utterance, speaker = (lambda u: u), (lambda u: u[:4])
    sets = {"ls": Set("ls", systems(old_ls), utterance), "ifa": Set("ifa", systems(old_ifa), speaker)}
    for model in ("v3", "hybrid110", "v2", "tdt1b"):
        for name in ("ls", "ifa"):
            records = load(HERE / f"outputs/{model}_{name}.jsonl") or load(HERE / f"outputs/{model}_{name}_smoke.jsonl")
            if not records:
                continue
            key = speaker if name == "ifa" else utterance
            new = Set(f"{model}_{name}", systems([r for r in records if not r["dropped"]]), key)
            report[new.name] = {s: new.row(s) for s in new.by}
            report[new.name + " context"] = {s: context(new.by[s], key) for s in ("tdt:departure", "ctc_head") if s in new.by}
            if "ctc_head" in new.by:
                report[new.name + " tdt over ctc head"] = {f: new.ratio("tdt:departure", "ctc_head", f) for f in ("start_err", "end_err")}
            left = [r for r in records if r["dropped"]]
            if left:
                extra = left + (load(HERE / "outputs/baselines_dropped.jsonl") if model == "v3" else [])
                everything = systems(records + (load(HERE / "outputs/baselines_dropped.jsonl") if model == "v3" else []))
                if model == "v3":
                    everything["ctc_viterbi"] = everything.get("ctc_viterbi", []) + sets["ls"].by["ctc_viterbi"]
                    everything["mms_ctc"] = everything.get("mms_ctc", []) + sets["ls"].by["mms_ctc"]
                only, all_ = Set("d", systems(extra), key), Set("a", everything, key)
                report[new.name + " dropped utterances only"] = {s: only.row(s) for s in only.by}
                report[new.name + " all 2620"] = {s: all_.row(s) for s in all_.by}
    for name, s in sets.items():
        report[f"published {name}"] = {k: s.row(k) for k in s.by}
        ref = "tdt_viterbi"
        report[f"published {name} ratios"] = {f"{k} {f}": s.ratio(ref, k, f) for k in s.by if k != ref for f in ("start_err", "end_err")}
        report[f"published {name} context"] = {k: context(s.by[k], s.key) for k in s.by if k in ("tdt_viterbi", "mms_ctc", "ctc_viterbi")}
    # Aligner and decoding on the words both have, offsets learned on those words.
    for name, s in sets.items():
        ident = lambda r: (r["utt"], r["word"], r["ref_start"])
        a, b = s.by["tdt_viterbi"], s.by["tdt_greedy"]
        both = {ident(r) for r in a} & {ident(r) for r in b}
        pair = {k: [r for r in v if ident(r) in both] for k, v in (("aligner", a), ("decoding", b))}
        report[f"published {name} shared words"] = {k: round(float(np.abs(corrected(v, "start_err", s.key)).mean()), 2) for k, v in pair.items()} | {"words": len(both)}
    (HERE / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, table in report.items():
        print("##", name)
        for k, v in (table.items() if isinstance(table, dict) else []):
            print("  ", k, v)


if __name__ == "__main__":
    main()
