"""Exhaustive enumeration of undirected simple graphs on a small vertex set.

A graph on [N] = {0, ..., N-1} is stored as a 0/1 vector over the
N(N-1)/2 vertex pairs, in the lexicographic order of itertools.combinations.
"""
from itertools import combinations

import numpy as np


def pairs(n):
    """Vertex pairs (i, j), i < j, in the order used for edge vectors."""
    return list(combinations(range(n), 2))


def all_graphs(n):
    """Every graph on n vertices as rows of a (2**E, E) uint8 array.

    Row k is the binary expansion of k, so row 0 is the empty graph and
    the last row is the complete graph. Feasible up to n = 7 (2**21 rows).
    """
    e = n * (n - 1) // 2
    k = np.arange(2**e, dtype=np.int64)[:, None]
    return ((k >> np.arange(e)) & 1).astype(np.uint8)


def triangle_counts(graphs, n):
    """Number of triangles in each graph (rows of an edge-vector array)."""
    idx = {p: c for c, p in enumerate(pairs(n))}
    t = np.zeros(graphs.shape[0], dtype=np.int64)
    for a, b, c in combinations(range(n), 3):
        t += graphs[:, idx[(a, b)]] & graphs[:, idx[(a, c)]] & graphs[:, idx[(b, c)]]
    return t


def selection_index(N, n):
    """Encode S_{n,N}: for each N-vertex graph, the index of the induced
    subgraph on the first n vertices among all n-vertex graphs."""
    big = pairs(N)
    keep = [big.index(p) for p in pairs(n)]
    sub = all_graphs(N)[:, keep].astype(np.int64)
    return sub @ (1 << np.arange(len(keep)))
