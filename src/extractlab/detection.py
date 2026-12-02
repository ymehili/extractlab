"""Query-stream monitors that flag likely extraction attempts.

:class:`PradaDetector` follows Juuti et al. (PRADA, 2019): for each new query
it records the distance to the closest previous query of the same predicted
class. Benign traffic gives a roughly normal distribution of these distances;
synthetic or coverage-maximising attack traffic distorts it. A Shapiro-Wilk
statistic below ``threshold`` raises an alarm.

:class:`DiversityMonitor` is a simpler, model-free heuristic: attackers that
use core-set selection send unusually spread-out queries, so the mean
nearest-neighbour distance of a client's queries is compared with that of a
reference sample of benign traffic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

__all__ = ["ExtractionAlarm", "PradaDetector", "DiversityMonitor", "DetectionReport"]


class ExtractionAlarm(RuntimeError):
    """Raised by a monitor in blocking mode when it decides to refuse service."""


@dataclass
class DetectionReport:
    flagged: bool
    statistic: float
    threshold: float
    n_observed: int
    history: list[float] = field(default_factory=list)


def _flat(images: np.ndarray) -> np.ndarray:
    return np.asarray(images, dtype=np.float64).reshape(len(images), -1)


class PradaDetector:
    def __init__(self, classifier, *, threshold: float = 0.93, min_samples: int = 30, block: bool = False) -> None:
        if not 0 < threshold < 1:
            raise ValueError("threshold must lie in (0, 1)")
        self.classifier = classifier
        self.threshold = threshold
        self.min_samples = max(3, int(min_samples))
        self.block = block
        self._growing: dict[int, list[np.ndarray]] = {}
        self._distances: list[float] = []
        self.history: list[float] = []
        self.n_observed = 0

    def observe(self, images: np.ndarray) -> None:
        flat = _flat(images)
        labels = np.asarray(self.classifier.predict_proba(images)).argmax(1)
        for x, y in zip(flat, labels):
            bucket = self._growing.setdefault(int(y), [])
            if bucket:
                d = float(np.sqrt(((np.stack(bucket) - x) ** 2).sum(1)).min())
                self._distances.append(d)
            bucket.append(x)
        self.n_observed += len(flat)
        if len(self._distances) >= self.min_samples:
            self.history.append(self.statistic())
            if self.block and self.history[-1] < self.threshold:
                raise ExtractionAlarm(f"PRADA statistic {self.history[-1]:.3f} < {self.threshold}")

    def statistic(self) -> float:
        if len(self._distances) < 3:
            return 1.0
        sample = np.asarray(self._distances[-5000:])
        if np.ptp(sample) == 0:
            return 0.0
        return float(stats.shapiro(sample).statistic)

    def report(self) -> DetectionReport:
        s = self.statistic()
        flagged = len(self._distances) >= self.min_samples and s < self.threshold
        return DetectionReport(flagged, s, self.threshold, self.n_observed, list(self.history))


class DiversityMonitor:
    """Flag a client whose queries are much more spread out than benign traffic."""

    def __init__(self, reference: np.ndarray, *, ratio: float = 1.15, block: bool = False) -> None:
        reference = _flat(reference)
        if len(reference) < 2:
            raise ValueError("need at least two reference images")
        self.reference = reference
        self.ratio = ratio
        self.block = block
        self._seen: list[np.ndarray] = []

    @staticmethod
    def _mean_nn(x: np.ndarray) -> float:
        sq = (x**2).sum(1)
        d = np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0)
        np.fill_diagonal(d, np.inf)
        return float(np.sqrt(d.min(1)).mean())

    def _baseline(self, n: int) -> float:
        rng = np.random.default_rng(0)
        size = min(n, len(self.reference))
        return float(np.mean([self._mean_nn(self.reference[rng.choice(len(self.reference), size, replace=False)]) for _ in range(5)]))

    def observe(self, images: np.ndarray) -> None:
        self._seen.extend(_flat(images))
        if self.block and self.report().flagged:
            raise ExtractionAlarm("query diversity well above the benign baseline")

    def statistic(self) -> float:
        if len(self._seen) < 2:
            return 0.0
        seen = np.stack(self._seen)
        return self._mean_nn(seen) / max(self._baseline(len(seen)), 1e-12)

    def report(self) -> DetectionReport:
        s = self.statistic()
        return DetectionReport(len(self._seen) >= 2 and s > self.ratio, s, self.ratio, len(self._seen))
