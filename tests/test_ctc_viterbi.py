"""CTC baseline check: brute-force every frame labelling that collapses to the labels."""

import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ctc_viterbi import ctc_forced_align  # noqa: E402


def collapse(seq, blank):
    out, prev = [], None
    for s in seq:
        if s != prev and s != blank:
            out.append(s)
        prev = s
    return out


@pytest.mark.parametrize("labels", [[1], [1, 2], [1, 1], [2, 1, 2], [1, 1, 2]])
@pytest.mark.parametrize("seed", range(4))
def test_ctc_matches_brute_force(labels, seed):
    T, V, blank = 6, 3, 0
    rng = np.random.default_rng(seed)
    lp = rng.normal(size=(T, V))
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    best, best_seq = -np.inf, None
    for seq in itertools.product(range(V), repeat=T):
        if collapse(seq, blank) == labels:
            s = sum(lp[t, c] for t, c in enumerate(seq))
            if s > best:
                best, best_seq = s, seq
    score, starts, ends = ctc_forced_align(lp, labels, blank)
    assert score == pytest.approx(best, abs=1e-9)
    # starts/ends must cover the label frames of the best labelling
    assert np.all(starts < ends) and np.all(np.diff(starts) > 0)
    for u, (a, b) in enumerate(zip(starts, ends)):
        assert all(best_seq[t] == labels[u] for t in range(a, b))
