import itertools

import numpy as np
import pytest

from posterior import token_posteriors


def paths(T, U, durations, t=0, u=0):
    """Every path as a list of (t, u, is_token, k)."""
    for k, d in enumerate(durations):
        if d > 0:
            if t + d == T and u == U:
                yield [(t, u, False, k)]
            if t + d < T:
                for rest in paths(T, U, durations, t + d, u):
                    yield [(t, u, False, k)] + rest
        if u < U and t + d < T:
            for rest in paths(T, U, durations, t + d, u + 1):
                yield [(t, u, True, k)] + rest


@pytest.mark.parametrize("seed", range(4))
def test_matches_enumeration(seed):
    rng = np.random.default_rng(seed)
    T, U, durations = 5, 3, [0, 1, 2, 3]
    tok, blank, dur = (np.log(rng.uniform(0.05, 1, s)) for s in ((T, U), (T, U + 1), (T, U + 1, 4)))
    want, z = np.zeros((T, U, 4)), 0.0
    for p in paths(T, U, durations):
        s = np.exp(sum((tok[t, u] if token else blank[t, u]) + dur[t, u, k] for t, u, token, k in p))
        z += s
        for t, u, token, k in p:
            if token:
                want[t, u, k] += s
    np.testing.assert_allclose(token_posteriors(tok, blank, dur, durations), want / z, atol=1e-9)
