"""Datasets and the three-way split used by every experiment.

An extraction experiment needs three disjoint image sets:

* ``victim``  - private data the provider trains the victim model on;
* ``pool``    - public, *unlabelled* images the attacker may send to the API;
* ``test``    - hidden images used only by the referee to measure fidelity.

The default dataset is scikit-learn's bundled 8x8 handwritten digits, which
ships with scikit-learn and needs no network access. MNIST (28x28) can be
fetched from OpenML on demand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["Split", "load_dataset", "make_split", "available_datasets"]


@dataclass(frozen=True)
class Split:
    """Disjoint victim / public-pool / hidden-test partition of a dataset."""

    victim_x: np.ndarray
    victim_y: np.ndarray
    pool_x: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    num_classes: int
    name: str = "custom"
    meta: dict = field(default_factory=dict)

    @property
    def image_shape(self) -> tuple[int, int]:
        return tuple(self.victim_x.shape[1:3])  # type: ignore[return-value]

    def summary(self) -> str:
        h, w = self.image_shape
        return (
            f"{self.name}: {h}x{w} images, {self.num_classes} classes | "
            f"victim={len(self.victim_x)} pool={len(self.pool_x)} test={len(self.test_x)}"
        )


def _load_digits() -> tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import load_digits

    bunch = load_digits()
    images = bunch.images.astype(np.float32) / 16.0
    return images, bunch.target.astype(np.int64)


def _load_mnist(cache_dir: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    cache = Path(cache_dir or Path.home() / ".cache" / "extractlab")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "mnist.npz"
    if path.exists():
        with np.load(path) as stored:
            return stored["x"], stored["y"]
    from sklearn.datasets import fetch_openml

    raw = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    x = (raw.data.reshape(-1, 28, 28) / 255.0).astype(np.float32)
    y = raw.target.astype(np.int64)
    np.savez_compressed(path, x=x, y=y)
    return x, y


_LOADERS = {"digits": _load_digits, "mnist": _load_mnist}


def available_datasets() -> list[str]:
    return sorted(_LOADERS)


def load_dataset(name: str = "digits") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(images, labels)`` with images as float32 in ``[0, 1]``."""
    try:
        loader = _LOADERS[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; choose from {available_datasets()}") from None
    return loader()


def make_split(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    victim: float | int = 0.5,
    pool: float | int = 0.3,
    test: float | int | None = None,
    seed: int = 0,
    name: str = "custom",
) -> Split:
    """Shuffle once with ``seed`` and cut the data into three disjoint parts.

    Sizes may be fractions of the dataset or absolute counts. ``test`` defaults
    to everything that remains after the victim and pool parts.
    """
    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if images.ndim != 3:
        raise ValueError("images must have shape (N, H, W)")
    if len(images) != len(labels):
        raise ValueError("images and labels must have the same length")
    n = len(images)

    def count(value: float | int) -> int:
        if isinstance(value, float):
            if not 0 < value < 1:
                raise ValueError("fractional sizes must lie in (0, 1)")
            return int(round(value * n))
        return int(value)

    n_victim, n_pool = count(victim), count(pool)
    n_test = n - n_victim - n_pool if test is None else count(test)
    if min(n_victim, n_pool, n_test) < 1 or n_victim + n_pool + n_test > n:
        raise ValueError(f"cannot split {n} items into {n_victim}/{n_pool}/{n_test}")

    order = np.random.default_rng(seed).permutation(n)
    a, b = n_victim, n_victim + n_pool
    v, p, t = order[:a], order[a:b], order[b : b + n_test]
    return Split(
        victim_x=images[v],
        victim_y=labels[v],
        pool_x=images[p],
        test_x=images[t],
        test_y=labels[t],
        num_classes=int(labels.max()) + 1,
        name=name,
        meta={"seed": seed},
    )


def split_dataset(name: str = "digits", *, seed: int = 0, **sizes) -> Split:
    """Convenience: :func:`load_dataset` followed by :func:`make_split`."""
    x, y = load_dataset(name)
    return make_split(x, y, seed=seed, name=name, **sizes)


__all__.append("split_dataset")
