"""Consistency under sampling schemes other than vertex selection.
"""
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np

from .graphs import all_graphs, pairs

SCHEMES = ("vertex", "edge", "path", "snowball")


@lru_cache(maxsize=None)
def graph_stats(N):
    """Edge, triangle and wedge counts, degrees and per-vertex triangle counts
    of every undirected graph on N vertices (rows in `all_graphs` order)."""
    g = all_graphs(N)
    idx = {p: c for c, p in enumerate(pairs(N))}
    col = lambda i, j: g[:, idx[(min(i, j), max(i, j))]].astype(np.int32)
    deg = np.stack([sum(col(v, u) for u in range(N) if u != v) for v in range(N)], axis=1)
    tv = np.zeros((g.shape[0], N), dtype=np.int32)
    for a, b, c in combinations(range(N), 3):
        t = col(a, b) * col(a, c) * col(b, c)
        tv[:, a] += t
        tv[:, b] += t
        tv[:, c] += t
    stats = {
        "E": deg.sum(axis=1, dtype=np.int64) // 2,
        "T": tv.sum(axis=1, dtype=np.int64) // 3,
        "W": (deg.astype(np.int64) * (deg - 1) // 2).sum(axis=1),
        "deg": deg,
        "tv": tv,
    }
    for a in stats.values():
        a.setflags(write=False)
    return stats


def scheme_probs_given_graph(N, scheme):
    """For every graph on N vertices: P(sample has k edges | Y_N = y), k = 0..3,
    and whether the scheme can produce a sample from y.

    Returns (probs, defined) with shapes (2**C(N,2), 4) and (2**C(N,2),).
    """
    s = graph_stats(N)
    E, T, W = (s[k].astype(float) for k in ("E", "T", "W"))
    probs = np.zeros((E.size, 4))
    if scheme == "vertex":
        t3 = T
        t2 = W - 3 * T
        t1 = E * (N - 2) - 2 * t2 - 3 * t3
        t0 = comb(N, 3) - t1 - t2 - t3
        probs[:] = np.stack([t0, t1, t2, t3], axis=1) / comb(N, 3)
        return probs, np.ones(E.size, dtype=bool)
    if scheme == "edge":
        defined = E > 0
        d = np.where(defined, E * (N - 2), 1.0)
        probs[:, 3] = 3 * T / d
        probs[:, 2] = (2 * W - 6 * T) / d
        probs[:, 1] = 1 - probs[:, 2] - probs[:, 3]
    elif scheme == "path":
        defined = W > 0
        probs[:, 3] = 3 * T / np.where(defined, W, 1.0)
        probs[:, 2] = 1 - probs[:, 3]
    elif scheme == "snowball":
        deg, tv = s["deg"], s["tv"]
        ok = deg >= 2
        defined = ok.any(axis=1)
        local = np.where(ok, tv / np.maximum(deg * (deg - 1) / 2, 1), 0.0)
        probs[:, 3] = local.sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
        probs[:, 2] = 1 - probs[:, 3]
    else:
        raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")
    probs[~defined] = 0.0
    return probs, defined


def sampled_class_probs(prob_N, N, scheme):
    """Distribution of the number of edges in the 3-vertex sample, when the
    population graph has distribution prob_N, conditioned on the scheme
    producing a sample."""
    probs, defined = scheme_probs_given_graph(N, scheme)
    w = prob_N * defined
    return w @ probs / w.sum()


def class_probs(prob_3):
    """Edge-count distribution of a distribution over the 8 graphs on 3 vertices."""
    k = np.array([bin(g).count("1") for g in range(8)])
    return np.bincount(k, weights=prob_3, minlength=4)


def scheme_gap(model, N, scheme, **params):
    """TV distance between the edge-count distributions of the 3-vertex sample
    from Y_N under `scheme` and of Y_3, both from `model`."""
    p = sampled_class_probs(model(N, **params), N, scheme)
    q = class_probs(model(3, **params))
    return 0.5 * np.abs(p - q).sum()
