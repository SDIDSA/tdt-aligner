"""Forward-backward over the TDT lattice of tdt_viterbi.py: where each token is likely to leave from."""
import numpy as np

from tdt_viterbi import NEG, tdt_lattice


def token_posteriors(tok_lp, blank_lp, dur_lp, durations):
    """(T, U, K) posterior that token u+1's arc leaves frame t with durations[k]."""
    T, U = tok_lp.shape
    logz, alpha, _ = tdt_lattice(tok_lp, blank_lp, dur_lp, durations, mode="sum")
    beta = np.full((T, U + 1), NEG)
    for t in range(T - 1, -1, -1):
        acc = np.full(U + 1, NEG)
        for k, d in enumerate(durations):
            if d == 0:
                continue
            blank = blank_lp[t] + dur_lp[t, :, k]
            if t + d < T:
                acc = np.logaddexp(acc, blank + beta[t + d])
                acc[:U] = np.logaddexp(acc[:U], tok_lp[t] + dur_lp[t, :U, k] + beta[t + d, 1:])
            elif t + d == T:                      # only the final blank may reach frame T
                acc[U] = np.logaddexp(acc[U], blank[U])
        if 0 in durations:                        # tokens that stay on frame t
            w = tok_lp[t] + dur_lp[t, :U, durations.index(0)]
            for u in range(U - 1, -1, -1):
                acc[u] = np.logaddexp(acc[u], w[u] + acc[u + 1])
        beta[t] = acc
    post = np.zeros((T, U, len(durations)))
    for k, d in enumerate(durations):
        n = T - d
        if n <= 0:
            continue
        post[:n, :, k] = np.exp(alpha[:n, :U] + tok_lp[:n] + dur_lp[:n, :U, k] + beta[d:, 1:] - logz)
    return post
