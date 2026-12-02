"""Query selection: which public images should an attacker spend its budget on?

All strategies look only at the *unlabelled* pool; none of them queries the
API. They return indices into the pool, without repetition.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "random_selection",
    "kcenter_selection",
    "hybrid_selection",
    "cluster_selection",
    "SELECTORS",
    "select",
]


def _check(pool: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    pool = np.asarray(pool, dtype=np.float32)
    if len(pool) == 0:
        raise ValueError("the public pool is empty")
    if n < 1:
        raise ValueError("the selection size must be positive")
    return pool, min(int(n), len(pool))


def _unit_rows(pool: np.ndarray) -> np.ndarray:
    flat = pool.reshape(len(pool), -1).astype(np.float64)
    flat -= flat.mean(1, keepdims=True)
    return flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)


def random_selection(pool: np.ndarray, n: int, *, seed: int = 0) -> np.ndarray:
    """Uniform sample without replacement: the classic baseline."""
    pool, n = _check(pool, n)
    return np.random.default_rng(seed).choice(len(pool), n, replace=False)


def _greedy_cover(features: np.ndarray, chosen: list[int], n: int) -> np.ndarray:
    """Farthest-first traversal (greedy k-center) starting from ``chosen``.

    Distances are squared Euclidean on unit vectors, computed incrementally so
    memory stays ``O(N)`` instead of materialising the ``N x N`` matrix.
    """
    nearest = np.full(len(features), np.inf)
    for index in chosen:
        nearest = np.minimum(nearest, ((features - features[index]) ** 2).sum(1))
    while len(chosen) < n:
        nearest[chosen] = -1.0
        index = int(nearest.argmax())
        chosen.append(index)
        nearest = np.minimum(nearest, ((features - features[index]) ** 2).sum(1))
    return np.asarray(chosen, dtype=np.int64)


def kcenter_selection(pool: np.ndarray, n: int, *, seed: int = 0) -> np.ndarray:
    """Core-set selection: repeatedly take the image farthest from all chosen ones."""
    pool, n = _check(pool, n)
    first = int(np.random.default_rng(seed).integers(len(pool)))
    return _greedy_cover(_unit_rows(pool), [first], n)


def hybrid_selection(pool: np.ndarray, n: int, *, seed: int = 0, random_fraction: float = 0.5) -> np.ndarray:
    """Half random (keeps the natural class balance), half k-center (covers outliers)."""
    pool, n = _check(pool, n)
    if not 0 <= random_fraction <= 1:
        raise ValueError("random_fraction must lie in [0, 1]")
    k = max(1, int(round(n * random_fraction)))
    start = np.random.default_rng(seed).choice(len(pool), min(k, n), replace=False).tolist()
    return _greedy_cover(_unit_rows(pool), start, n)


def cluster_selection(pool: np.ndarray, n: int, *, seed: int = 0, clusters: int = 20) -> np.ndarray:
    """Stratified sampling over k-means clusters of the pool, proportional to size."""
    from sklearn.cluster import KMeans

    pool, n = _check(pool, n)
    clusters = max(1, min(clusters, n, len(pool)))
    assign = KMeans(clusters, n_init=4, random_state=seed).fit_predict(_unit_rows(pool))
    rng = np.random.default_rng(seed)
    sizes = np.bincount(assign, minlength=clusters)
    quota = np.floor(sizes / sizes.sum() * n).astype(int)
    # Hand the leftover picks to the clusters with the largest remainders.
    remainder = sizes / sizes.sum() * n - quota
    for c in np.argsort(-remainder)[: n - quota.sum()]:
        quota[c] += 1
    picked: list[int] = []
    for c in range(clusters):
        members = np.flatnonzero(assign == c)
        take = min(quota[c], len(members))
        picked.extend(rng.choice(members, take, replace=False).tolist())
    leftover = np.setdiff1d(np.arange(len(pool)), picked)
    if len(picked) < n:
        picked.extend(rng.choice(leftover, n - len(picked), replace=False).tolist())
    return np.asarray(picked[:n], dtype=np.int64)


SELECTORS = {
    "random": random_selection,
    "kcenter": kcenter_selection,
    "hybrid": hybrid_selection,
    "cluster": cluster_selection,
}


def select(strategy: str, pool: np.ndarray, n: int, *, seed: int = 0) -> np.ndarray:
    try:
        selector = SELECTORS[strategy]
    except KeyError:
        raise ValueError(f"unknown selection strategy {strategy!r}; choose from {sorted(SELECTORS)}") from None
    return selector(pool, n, seed=seed)
