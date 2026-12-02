"""A budgeted black-box prediction API, the only thing an attacker can touch."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import Classifier

__all__ = ["QueryBudgetExceeded", "PredictionAPI", "QueryRecord"]


class QueryBudgetExceeded(RuntimeError):
    """Raised when a client asks for more predictions than it is allowed."""


@dataclass
class QueryRecord:
    images: list[np.ndarray] = field(default_factory=list)

    @property
    def count(self) -> int:
        return sum(len(batch) for batch in self.images)

    def stacked(self) -> np.ndarray:
        if not self.images:
            return np.zeros((0, 0, 0), np.float32)
        return np.concatenate(self.images)


class PredictionAPI:
    """Serve ``labels`` and ``probabilities`` from a victim through a defense.

    The API enforces a hard query budget, records every query (so detectors and
    referees can inspect it) and optionally hands each batch to a monitor that
    may refuse service by raising an exception.
    """

    def __init__(self, victim: Classifier, defense=None, *, budget: int = 500, monitor=None) -> None:
        if budget < 0:
            raise ValueError("budget must be non-negative")
        self._victim = victim
        self._defense = defense
        self._monitor = monitor
        self.budget = int(budget)
        self.log = QueryRecord()

    @property
    def used(self) -> int:
        return self.log.count

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def query(self, images: np.ndarray) -> dict:
        images = np.asarray(images, dtype=np.float32)
        if images.ndim != 3:
            raise ValueError("query images must have shape (N, H, W)")
        if len(images) > self.remaining:
            raise QueryBudgetExceeded(f"requested {len(images)} predictions, {self.remaining} left of {self.budget}")
        if self._monitor is not None:
            self._monitor.observe(images)
        self.log.images.append(images.copy())
        clean = np.asarray(self._victim.predict_proba(images), dtype=np.float64)
        served = clean if self._defense is None else self._defense.apply(clean, images)
        served = np.asarray(served, dtype=np.float64)
        return {"labels": served.argmax(1).astype(np.int64), "probabilities": served.astype(np.float32)}
