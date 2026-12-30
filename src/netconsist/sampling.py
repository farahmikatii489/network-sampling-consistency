"""Consistency under sampling schemes other than vertex selection.

Each scheme observes the induced subgraph on 3 vertices:

- vertex: 3 vertices uniformly at random
- edge: a random edge, then a random third vertex
- path: a random 2-path
- snowball: a random vertex of degree ≥ 2, then 2 of its neighbours. This is a
  single wave from one seed that keeps two contacts. Snowball sampling usually
  means following all (or a fixed number of) contacts over several waves.
"""
from functools import lru_cache
from itertools import combinations

import numpy as np

from ._kernels import SCHEMES, _scheme_probs_rows
from .graphs import all_graphs, pairs

# Fewest edges a 3-vertex sample can have under each scheme.
MIN_EDGES = {"vertex": 0, "edge": 1, "path": 2, "snowball": 2}


def _check_scheme(scheme):
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")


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
    _check_scheme(scheme)
    s = graph_stats(N)
    probs = _scheme_probs_rows(N, s["E"], s["T"], s["deg"], s["tv"], SCHEMES.index(scheme))
    defined = ~np.isnan(probs[:, 0])
    probs[~defined] = 0.0
    return probs, defined


def sampled_class_probs(prob_N, N, scheme):
    """Distribution of the number of edges in the 3-vertex sample, when the
    population graph has distribution prob_N, conditioned on the scheme
    producing a sample."""
    probs, defined = scheme_probs_given_graph(N, scheme)
    w = prob_N * defined
    if w.sum() == 0:
        raise ValueError(f"{scheme} sampling can never produce a 3-vertex sample from this model")
    return w @ probs / w.sum()


def class_probs(prob_3):
    """Edge-count distribution of a distribution over the 8 graphs on 3 vertices."""
    k = np.array([bin(g).count("1") for g in range(8)])
    return np.bincount(k, weights=prob_3, minlength=4)


def through_scheme(p3, scheme):
    """Edge-count distribution of Y_3 when it is itself sampled by `scheme`.

    On 3 vertices the sample is the whole graph whenever the scheme can produce one,
    so this is p3 conditioned on having at least MIN_EDGES[scheme] edges.
    """
    _check_scheme(scheme)
    q = np.where(np.arange(4) >= MIN_EDGES[scheme], p3, 0.0)
    if q.sum() == 0:
        raise ValueError(f"{scheme} sampling can never produce a 3-vertex sample from this model")
    return q / q.sum()


def scheme_gap(model, N, scheme, same_scheme=False, **params):
    """TV distance between the edge-count distributions of the 3-vertex sample
    from Y_N under `scheme` and of Y_3, both from `model`.

    Edge, path and snowball samples always contain an edge, so they can never match
    a Y_3 that may be empty. With same_scheme=True, Y_3 is sampled by the same scheme
    first, which removes that part of the gap.
    """
    p = sampled_class_probs(model(N, **params), N, scheme)
    q = class_probs(model(3, **params))
    if same_scheme:
        q = through_scheme(q, scheme)
    return 0.5 * np.abs(p - q).sum()
