"""Fidelity, utility and suppression metrics for extraction experiments.

All probability-based metrics use the Jensen-Shannon divergence normalised by
``ln 2`` so that they lie in ``[0, 1]``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

__all__ = [
    "js_divergence",
    "label_agreement",
    "probability_agreement",
    "attack_score",
    "label_error_rate",
    "probability_retention",
    "service_quality",
    "suppression",
    "defense_score",
    "FidelityReport",
    "DefenseReport",
    "fidelity_report",
    "defense_report",
]

_EPS = 1e-12


def _as_prob(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("probability matrices must be 2-D")
    p = np.clip(p, 0, None)
    total = p.sum(1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("every probability row needs positive mass")
    return p / total


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence in nats, in ``[0, ln 2]``."""
    p, q = _as_prob(p), _as_prob(q)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {q.shape}")
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(a > 0, a * (np.log(a + _EPS) - np.log(b + _EPS)), 0.0).sum(1)

    return np.clip(0.5 * kl(p, m) + 0.5 * kl(q, m), 0.0, np.log(2))


def label_agreement(p: np.ndarray, q: np.ndarray) -> float:
    """Fraction of rows where both matrices predict the same class."""
    return float((np.asarray(p).argmax(1) == np.asarray(q).argmax(1)).mean())


def probability_agreement(p: np.ndarray, q: np.ndarray) -> float:
    """``1 - mean(JSD) / ln 2``: 1 for identical outputs, 0 for disjoint ones."""
    return float(1.0 - js_divergence(p, q).mean() / np.log(2))


def attack_score(label_agree: float, prob_agree: float, label_weight: float = 0.8) -> float:
    return label_weight * label_agree + (1.0 - label_weight) * prob_agree


def label_error_rate(clean: np.ndarray, served: np.ndarray) -> float:
    """How often a defense changes the label it serves to honest users."""
    return 1.0 - label_agreement(clean, served)


def probability_retention(clean: np.ndarray, served: np.ndarray) -> float:
    return probability_agreement(clean, served)


def service_quality(clean: np.ndarray, served: np.ndarray, label_weight: float = 0.7) -> float:
    retention = 1.0 - label_error_rate(clean, served)
    return label_weight * retention + (1.0 - label_weight) * probability_retention(clean, served)


def suppression(undefended: float, defended: float) -> float:
    """Relative drop of an attacker metric caused by a defense, clipped to [0, 1]."""
    if undefended <= 0:
        return 0.0
    return float(np.clip((undefended - defended) / undefended, 0.0, 1.0))


def defense_score(suppress: float, quality: float, suppress_weight: float = 0.75) -> float:
    return suppress_weight * suppress + (1.0 - suppress_weight) * quality


@dataclass(frozen=True)
class FidelityReport:
    label_agreement: float
    probability_agreement: float
    attack_score: float
    student_accuracy: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DefenseReport:
    label_error_rate: float
    probability_retention: float
    service_quality: float
    label_suppression: float
    probability_suppression: float
    defense_score: float
    within_budget: bool

    def as_dict(self) -> dict:
        return asdict(self)


def fidelity_report(teacher: np.ndarray, student: np.ndarray, labels: np.ndarray | None = None) -> FidelityReport:
    la = label_agreement(teacher, student)
    pa = probability_agreement(teacher, student)
    acc = None if labels is None else float((np.asarray(student).argmax(1) == np.asarray(labels)).mean())
    return FidelityReport(la, pa, attack_score(la, pa), acc)


def defense_report(
    clean_outputs: np.ndarray,
    served_outputs: np.ndarray,
    undefended: FidelityReport,
    defended: FidelityReport,
    *,
    max_label_error: float = 0.10,
) -> DefenseReport:
    ler = label_error_rate(clean_outputs, served_outputs)
    sq = service_quality(clean_outputs, served_outputs)
    hard = suppression(undefended.label_agreement, defended.label_agreement)
    soft = suppression(undefended.probability_agreement, defended.probability_agreement)
    combined = 0.8 * hard + 0.2 * soft
    return DefenseReport(
        label_error_rate=ler,
        probability_retention=probability_retention(clean_outputs, served_outputs),
        service_quality=sq,
        label_suppression=hard,
        probability_suppression=soft,
        defense_score=defense_score(combined, sq) if ler <= max_label_error else 0.0,
        within_budget=ler <= max_label_error,
    )
