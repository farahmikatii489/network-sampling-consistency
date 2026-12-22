"""Exhaustive enumeration of small graphs.

An undirected graph on [N] = {0, ..., N-1} is stored as a 0/1 vector over
the N(N-1)/2 vertex pairs (i, j), i < j. A directed graph is stored as a 0/1
vector over the N(N-1) ordered pairs (i, j), i != j. In both cases the order
is the one returned by `pairs` or `ordered_pairs`.

The enumerations depend only on the number of vertices, not on any model
parameter, so they are cached and returned as read-only arrays.
"""
from functools import lru_cache
from itertools import combinations, permutations

import numpy as np


def pairs(n):
    """Vertex pairs (i, j), i < j, in the order used for undirected edge vectors."""
    return list(combinations(range(n), 2))


def ordered_pairs(n):
    """Ordered pairs (i, j), i != j, in the order used for directed edge vectors."""
    return list(permutations(range(n), 2))


def _read_only(a):
    a.setflags(write=False)
    return a


@lru_cache(maxsize=None)
def _all_binary(e):
    """Every 0/1 vector of length e as rows of a (2**e, e) uint8 array.

    Row k is the binary expansion of k (least significant bit first).
    """
    k = np.arange(2**e, dtype=np.int64)[:, None]
    return _read_only(((k >> np.arange(e)) & 1).astype(np.uint8))


def all_graphs(n):
    """Every undirected graph on n vertices. Feasible up to n = 7 (2**21 rows, ~44 MB)."""
    return _all_binary(n * (n - 1) // 2)


def all_digraphs(n):
    """Every directed graph on n vertices. Feasible up to n = 5 (2**20 rows)."""
    return _all_binary(n * (n - 1))


def triangle_counts(graphs, n):
    """Number of triangles in each undirected graph (rows of an edge-vector array)."""
    idx = {p: c for c, p in enumerate(pairs(n))}
    t = np.zeros(graphs.shape[0], dtype=np.int64)
    for a, b, c in combinations(range(n), 3):
        t += graphs[:, idx[(a, b)]] & graphs[:, idx[(a, c)]] & graphs[:, idx[(b, c)]]
    return t


@lru_cache(maxsize=None)
def all_edge_counts(n):
    """Edge count of every undirected graph on n vertices, in `all_graphs` order."""
    return _read_only(all_graphs(n).sum(axis=1, dtype=np.int64))


@lru_cache(maxsize=None)
def all_triangle_counts(n):
    """Triangle count of every undirected graph on n vertices, in `all_graphs` order."""
    return _read_only(triangle_counts(all_graphs(n), n))


@lru_cache(maxsize=None)
def selection_index(N, n, directed=False):
    """Encode S_{n,N}: for each graph on N vertices, the row index of its
    induced subgraph on the first n vertices among all graphs on n vertices."""
    pair_list = ordered_pairs if directed else pairs
    big = pair_list(N)
    keep = [big.index(p) for p in pair_list(n)]
    every = all_digraphs(N) if directed else all_graphs(N)
    return _read_only(every[:, keep].astype(np.int64) @ (1 << np.arange(len(keep))))
