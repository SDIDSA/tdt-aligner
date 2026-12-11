"""Correctness tests for the TDT lattice and forced aligner.

1. Brute force: enumerate every path on tiny lattices and compare with the
   Viterbi score (max) and the forward score (log-sum-exp).
2. NeMo: the forward score must equal minus NeMo's reference TDT loss
   (TDTLossPytorch), which proves we use the same lattice. Needs CUDA + NeMo.
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tdt_viterbi import BLANK, TOKEN, tdt_forced_align, tdt_lattice  # noqa: E402


def random_lattice(rng, T, U, K):
    tok = np.log(rng.uniform(0.05, 1.0, size=(T, U)))
    blank = np.log(rng.uniform(0.05, 1.0, size=(T, U + 1)))
    dur = rng.normal(size=(T, U + 1, K))
    dur = dur - np.log(np.exp(dur).sum(-1, keepdims=True))  # log-softmax over durations
    return tok, blank, dur


def all_paths(T, U, durations):
    """Yield every complete path as a list of (t, u, kind, k)."""
    def rec(t, u, path):
        for k, d in enumerate(durations):
            if d >= 1:
                if u == U and t + d == T:
                    yield path + [(t, u, BLANK, k)]
                elif t + d < T:
                    yield from rec(t + d, u, path + [(t, u, BLANK, k)])
            if u < U and t + d < T:
                yield from rec(t + d, u + 1, path + [(t, u, TOKEN, k)])
    yield from rec(0, 0, [])


def path_score(path, tok, blank, dur):
    s = 0.0
    for t, u, kind, k in path:
        s += (tok[t, u] if kind == TOKEN else blank[t, u]) + dur[t, u, k]
    return s


CASES = [
    (4, 1, [0, 1, 2]),
    (5, 2, [0, 1, 2]),
    (6, 3, [0, 1, 2, 3, 4]),
    (7, 2, [1, 2]),          # no zero duration
    (5, 4, [0, 1, 2]),       # more tokens than frames: needs d=0 chains
    (8, 3, [0, 1, 2, 3, 4]),
]


@pytest.mark.parametrize("T,U,durations", CASES)
@pytest.mark.parametrize("seed", range(5))
def test_matches_brute_force(T, U, durations, seed):
    rng = np.random.default_rng(seed)
    tok, blank, dur = random_lattice(rng, T, U, len(durations))
    scores = [path_score(p, tok, blank, dur) for p in all_paths(T, U, durations)]
    assert scores, "case must have at least one valid path"

    best, _, _ = tdt_lattice(tok, blank, dur, durations, mode="max")
    total, _, _ = tdt_lattice(tok, blank, dur, durations, mode="sum")
    assert best == pytest.approx(max(scores), abs=1e-9)
    assert total == pytest.approx(np.logaddexp.reduce(scores), abs=1e-9)

    ali = tdt_forced_align(tok, blank, dur, durations)
    path = [(a.t, a.u, a.kind, durations.index(a.duration)) for a in ali.arcs]
    assert path_score(path, tok, blank, dur) == pytest.approx(max(scores), abs=1e-9)
    assert len(ali.token_frames) == U
    assert np.all(np.diff(ali.token_frames) >= 0)


def test_obvious_alignment_is_recovered():
    """Tokens made very likely at frames 2, 5, 6 must be emitted there."""
    T, U, durations = 10, 3, [0, 1, 2, 3, 4]
    tok = np.full((T, U), math.log(1e-4))
    for u, t in enumerate([2, 5, 6]):
        tok[t, u] = math.log(0.99)
    blank = np.full((T, U + 1), math.log(0.5))
    dur = np.full((T, U + 1, len(durations)), math.log(1 / len(durations)))
    ali = tdt_forced_align(tok, blank, dur, durations)
    assert ali.token_frames.tolist() == [2, 5, 6]


def test_too_short_audio_raises():
    T, U, durations = 2, 3, [1, 2]  # no d=0: 3 tokens cannot fit in 2 frames
    rng = np.random.default_rng(0)
    tok, blank, dur = random_lattice(rng, T, U, len(durations))
    with pytest.raises(ValueError):
        tdt_forced_align(tok, blank, dur, durations)


def _nemo_loss_available():
    try:
        import torch
        from nemo.collections.asr.losses.rnnt_pytorch import TDTLossPytorch  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _nemo_loss_available(), reason="needs NeMo and CUDA")
@pytest.mark.parametrize("seed", range(3))
def test_forward_score_equals_nemo_tdt_loss(seed):
    import torch
    from nemo.collections.asr.losses.rnnt_pytorch import TDTLossPytorch

    T, U, V, durations = 6, 3, 5, [0, 1, 2, 3, 4]
    K, blank_id = len(durations), V
    g = torch.Generator().manual_seed(seed)
    acts = torch.randn(1, T, U + 1, V + 1 + K, generator=g)
    labels = torch.randint(0, V, (1, U), generator=g)

    loss_fn = TDTLossPytorch(blank=blank_id, durations=durations, reduction="sum")
    nemo_loss = loss_fn(acts=acts.cuda(), labels=labels.cuda(),
                        act_lens=torch.tensor([T]).cuda(), label_lens=torch.tensor([U]).cuda())

    label_lp = torch.log_softmax(acts[0, :, :, :-K], -1).numpy()
    dur_lp = torch.log_softmax(acts[0, :, :, -K:], -1).numpy()
    tok_lp = np.stack([label_lp[:, u, labels[0, u].item()] for u in range(U)], axis=1)
    blank_lp = label_lp[:, :, blank_id]
    total, _, _ = tdt_lattice(tok_lp, blank_lp, dur_lp, durations, mode="sum")
    # NeMo initialises unreachable states to -1000 instead of -inf; harmless here.
    assert total == pytest.approx(-nemo_loss.item(), abs=1e-3)
