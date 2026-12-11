"""Forced alignment over a Token-and-Duration Transducer (TDT) lattice.

The lattice is the one used by NeMo's TDT loss (Xu et al., ICML 2023, Eq. 7):

* nodes (t, u) with 0 <= t < T frames and 0 <= u <= U emitted labels;
* a blank arc of duration d >= 1 goes (t, u) -> (t + d, u);
* a token arc of duration d >= 0 goes (t, u) -> (t + d, u + 1) and emits y_{u+1};
* a path ends with a blank arc from (T - d, U) that lands exactly on frame T.

Every arc from node (t, u) scores  log P(label | t, u) + log P(d | t, u).

``tdt_lattice(..., mode="sum")`` gives the TDT log-likelihood (used to check the
lattice against NeMo); ``mode="max"`` gives the Viterbi score and back-pointers,
which ``tdt_forced_align`` turns into per-token emission frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

NEG = -1e30  # "minus infinity" that stays finite under addition

BLANK, TOKEN = 0, 1


@dataclass
class Arc:
    """One arc of the best path."""

    t: int          # source frame
    u: int          # source label index (tokens emitted so far)
    kind: int       # BLANK or TOKEN
    duration: int   # frames advanced


@dataclass
class Alignment:
    score: float                 # Viterbi log-score of the best path
    arcs: List[Arc]              # whole path, in time order
    token_frames: np.ndarray     # (U,) frame where token u's arc leaves
    token_durations: np.ndarray  # (U,) predicted duration of token u's arc


def _check(tok_lp, blank_lp, dur_lp, durations):
    T, U = tok_lp.shape
    if blank_lp.shape != (T, U + 1):
        raise ValueError(f"blank_lp must be (T, U+1) = {(T, U + 1)}, got {blank_lp.shape}")
    if dur_lp.shape != (T, U + 1, len(durations)):
        raise ValueError(f"dur_lp must be (T, U+1, K) = {(T, U + 1, len(durations))}, got {dur_lp.shape}")
    if any(d < 0 for d in durations):
        raise ValueError("durations must be >= 0")
    if not any(d > 0 for d in durations):
        raise ValueError("at least one duration must be > 0")
    return T, U


def tdt_lattice(tok_lp, blank_lp, dur_lp, durations: Sequence[int], mode: str = "max"):
    """Run the TDT recursion with the max (Viterbi) or log-sum-exp semiring.

    Args:
        tok_lp:   (T, U)        log P(y_{u+1} | t, u)
        blank_lp: (T, U + 1)    log P(blank | t, u)
        dur_lp:   (T, U + 1, K) log P(durations[k] | t, u)
        durations: the K durations, e.g. [0, 1, 2, 3, 4]
        mode: "max" or "sum"

    Returns:
        (score, alpha, back) where back is None for mode="sum", else an int array
        (T, U + 1, 4) holding (src_t, src_u, kind, k) for every reached node.
    """
    if mode not in ("max", "sum"):
        raise ValueError("mode must be 'max' or 'sum'")
    tok_lp = np.asarray(tok_lp, dtype=np.float64)
    blank_lp = np.asarray(blank_lp, dtype=np.float64)
    dur_lp = np.asarray(dur_lp, dtype=np.float64)
    T, U = _check(tok_lp, blank_lp, dur_lp, durations)
    durations = list(durations)
    k_zero = durations.index(0) if 0 in durations else None
    is_max = mode == "max"
    combine = np.maximum if is_max else np.logaddexp

    alpha = np.full((T, U + 1), NEG)
    back = np.full((T, U + 1, 4), -1, dtype=np.int64) if is_max else None
    alpha[0, 0] = 0.0
    us = np.arange(U + 1)

    for t in range(T):
        # 1) arcs from earlier frames (d >= 1): vectorised over u
        if t > 0:
            base = np.full(U + 1, NEG)
            base_back = np.full((U + 1, 4), -1, dtype=np.int64) if is_max else None
            for k, d in enumerate(durations):
                if d == 0 or d > t:
                    continue
                s = t - d
                cand_blank = alpha[s] + blank_lp[s] + dur_lp[s, :, k]
                cand_tok = np.full(U + 1, NEG)
                cand_tok[1:] = alpha[s, :U] + tok_lp[s] + dur_lp[s, :U, k]
                for cand, kind, src_u in ((cand_blank, BLANK, us), (cand_tok, TOKEN, us - 1)):
                    if is_max:
                        better = cand > base
                        base = np.where(better, cand, base)
                        base_back[better] = np.stack(
                            [np.full(U + 1, s), src_u, np.full(U + 1, kind), np.full(U + 1, k)], axis=1
                        )[better]
                    else:
                        base = np.logaddexp(base, cand)
            alpha[t] = base
            if is_max:
                back[t] = base_back

        # 2) zero-duration token arcs inside frame t: alpha[t, u] also gets
        #    alpha[t, u-1] + w[u-1]. Solved as a prefix scan over u.
        if k_zero is not None and U > 0:
            w = tok_lp[t] + dur_lp[t, :U, k_zero]          # (U,)
            S = np.concatenate([[0.0], np.cumsum(w)])      # S[u] = sum_{i<u} w[i]
            v = alpha[t] - S
            if is_max:
                run = np.maximum.accumulate(v)
                new = S + run
                # source j*(u) of the running max; if j*(u) < u the best way in
                # is a zero-duration token arc from (t, u-1).
                prev_run = np.concatenate([[-np.inf], run[:-1]])
                start_idx = np.maximum.accumulate(np.where(v >= prev_run, us, 0))
                from_chain = start_idx < us
                alpha[t] = np.where(from_chain, new, alpha[t])
                chain_u = us[from_chain]
                back[t, chain_u] = np.stack(
                    [np.full(chain_u.size, t), chain_u - 1, np.full(chain_u.size, TOKEN), np.full(chain_u.size, k_zero)],
                    axis=1,
                )
            else:
                alpha[t] = S + np.logaddexp.accumulate(v)

    # 3) final blank arc landing exactly on frame T
    score = NEG
    final_k = -1
    for k, d in enumerate(durations):
        if d == 0 or d > T:
            continue
        s = T - d
        cand = alpha[s, U] + blank_lp[s, U] + dur_lp[s, U, k]
        if is_max:
            if cand > score:
                score, final_k = cand, k
        else:
            score = np.logaddexp(score, cand)
    if is_max:
        return float(score), alpha, (back, final_k)
    return float(score), alpha, None


def tdt_forced_align(tok_lp, blank_lp, dur_lp, durations: Sequence[int]) -> Alignment:
    """Best (Viterbi) path through the TDT lattice for a fixed label sequence."""
    score, _, (back, final_k) = tdt_lattice(tok_lp, blank_lp, dur_lp, durations, mode="max")
    T, U = np.asarray(tok_lp).shape
    if score <= NEG / 2:
        raise ValueError("no valid alignment: audio too short for the transcript under these durations")
    d_final = durations[final_k]
    arcs = [Arc(T - d_final, U, BLANK, d_final)]
    t, u = T - d_final, U
    while (t, u) != (0, 0):
        s, su, kind, k = (int(x) for x in back[t, u])
        if s < 0:
            raise RuntimeError(f"broken back-pointer at node {(t, u)}")
        arcs.append(Arc(s, su, kind, durations[k]))
        t, u = s, su
    arcs.reverse()
    tok = [a for a in arcs if a.kind == TOKEN]
    assert len(tok) == U
    return Alignment(
        score=score,
        arcs=arcs,
        token_frames=np.array([a.t for a in tok], dtype=np.int64),
        token_durations=np.array([a.duration for a in tok], dtype=np.int64),
    )


def words_from_tokens(pieces: Sequence[str], token_frames, token_durations, frame_shift: float,
                      word_boundary: str = "▁"):
    """Group SentencePiece tokens into words with start/end times (seconds).

    Start = emission frame of the word's first token. End = landing frame of the
    word's last token arc (at least one frame after its start), capped by the
    next word's start.
    """
    words = []
    for i, p in enumerate(pieces):
        if p.startswith(word_boundary) or not words:
            words.append({"word": p.lstrip(word_boundary), "tokens": [i]})
        else:
            words[-1]["word"] += p
            words[-1]["tokens"].append(i)
    out = []
    for j, w in enumerate(words):
        first, last = w["tokens"][0], w["tokens"][-1]
        start_f = int(token_frames[first])
        end_f = max(int(token_frames[last] + token_durations[last]), start_f + 1)
        if j + 1 < len(words):
            next_start = int(token_frames[words[j + 1]["tokens"][0]])
            end_f = max(min(end_f, next_start), start_f)  # may be zero-length if both share a frame
        out.append({"word": w["word"], "start": round(start_f * frame_shift, 3),
                    "end": round(end_f * frame_shift, 3)})
    return out
