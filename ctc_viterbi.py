"""Plain CTC forced alignment (Viterbi over the blank-expanded label sequence).

This is the algorithm NeMo Forced Aligner (NFA) and torchaudio's forced_align use;
it is the baseline the TDT aligner is compared with.
"""

from __future__ import annotations

import numpy as np

NEG = -1e30


def ctc_forced_align(log_probs: np.ndarray, labels, blank: int):
    """Best CTC path for ``labels``.

    Args:
        log_probs: (T, V+1) frame log-probabilities.
        labels: U label ids (no blanks).
        blank: blank id.

    Returns:
        (score, token_start_frames (U,), token_end_frames (U,)) where end is exclusive.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T = lp.shape[0]
    labels = list(labels)
    U = len(labels)
    S = 2 * U + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = labels
    # a skip s-2 -> s is allowed into a label that differs from the previous label
    skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        skip[s] = ext[s] != ext[s - 2]

    alpha = np.full(S, NEG)
    alpha[0] = lp[0, blank]
    if S > 1:
        alpha[1] = lp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2
    for t in range(1, T):
        stay = alpha
        prev1 = np.concatenate([[NEG], alpha[:-1]])
        prev2 = np.where(skip, np.concatenate([[NEG, NEG], alpha[:-2]]), NEG)
        stacked = np.stack([stay, prev1, prev2])
        choice = np.argmax(stacked, axis=0)
        alpha = stacked[choice, np.arange(S)] + lp[t, ext]
        back[t] = choice

    if S > 1 and alpha[S - 2] > alpha[S - 1]:
        s, score = S - 2, alpha[S - 2]
    else:
        s, score = S - 1, alpha[S - 1]
    if score <= NEG / 2:
        raise ValueError("no valid CTC alignment (audio too short for transcript)")

    state = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        state[t] = s
        s -= int(back[t, s])
    starts = np.full(U, -1, dtype=np.int64)
    ends = np.full(U, -1, dtype=np.int64)
    for t in range(T):
        st = state[t]
        if st % 2 == 1:
            u = st // 2
            if starts[u] < 0:
                starts[u] = t
            ends[u] = t + 1
    return float(score), starts, ends
