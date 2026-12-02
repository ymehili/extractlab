"""Model extraction attacks against a :class:`~extractlab.api.PredictionAPI`.

Each attack receives the API, the unlabelled public pool and a budget, and
returns an :class:`AttackResult` holding a trained student classifier.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .models import StudentCNN, TorchClassifier, count_parameters, train_classifier
from .selection import select

__all__ = [
    "AttackResult",
    "query_api",
    "HardLabelAttack",
    "SoftLabelAttack",
    "SelfTrainingAttack",
    "ATTACKS",
    "make_attack",
]


@dataclass
class AttackResult:
    student: TorchClassifier
    query_indices: np.ndarray
    n_queries: int
    n_parameters: int
    extra: dict = field(default_factory=dict)


def query_api(api, images: np.ndarray, *, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Query in batches and validate every reply before trusting it.

    Rows are renormalised; a reply with NaNs, negative mass, empty rows or
    labels that disagree with the probability argmax is rejected outright,
    because silently training on corrupted supervision is worse than failing.
    """
    labels, probs = [], []
    for start in range(0, len(images), batch_size):
        reply = api.query(images[start : start + batch_size])
        labels.append(np.asarray(reply["labels"], dtype=np.int64))
        probs.append(np.asarray(reply["probabilities"], dtype=np.float64))
    y, p = np.concatenate(labels), np.concatenate(probs)
    if p.ndim != 2 or len(p) != len(images) or y.shape != (len(images),):
        raise ValueError("API reply has the wrong shape")
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("API returned non-finite or negative probabilities")
    mass = p.sum(1, keepdims=True)
    if (mass <= 0).any():
        raise ValueError("API returned an empty probability row")
    p = p / mass
    if not np.array_equal(y, p.argmax(1)):
        raise ValueError("API labels disagree with the probability argmax")
    return y, p.astype(np.float32)


class _BaseAttack:
    name = "base"

    def __init__(self, *, selection: str = "hybrid", epochs: int = 60, width: int = 16, seed: int = 0) -> None:
        self.selection = selection
        self.epochs = epochs
        self.width = width
        self.seed = seed

    def _new_student(self, num_classes: int, offset: int = 0) -> StudentCNN:
        torch.manual_seed(self.seed + offset)
        return StudentCNN(num_classes, self.width)

    def _gather(self, api, pool: np.ndarray, budget: int):
        n = min(int(budget), api.remaining, len(pool))
        if n < 1:
            raise ValueError("a positive budget and a non-empty pool are required")
        indices = select(self.selection, pool, n, seed=self.seed)
        labels, probs = query_api(api, pool[indices])
        return indices, labels, probs

    def run(self, api, pool: np.ndarray, budget: int, num_classes: int) -> AttackResult:
        raise NotImplementedError


class HardLabelAttack(_BaseAttack):
    """Train only on the returned top-1 labels (works even if scores are hidden)."""

    name = "hard"

    def run(self, api, pool, budget, num_classes):
        idx, labels, _ = self._gather(api, pool, budget)
        net = train_classifier(self._new_student(num_classes), pool[idx], labels, epochs=self.epochs, seed=self.seed)
        return AttackResult(TorchClassifier(net), idx, len(idx), count_parameters(net))


class SoftLabelAttack(_BaseAttack):
    """Knowledge distillation on the full probability vectors returned by the API.

    ``sharpen`` raises the targets to a power before renormalising (values < 1
    soften them); ``output_temperature`` rescales the student's final logits
    after training, which changes its confidence but never its predictions.
    """

    name = "soft"

    def __init__(self, *, sharpen: float = 1.0, output_temperature: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        if sharpen <= 0 or output_temperature <= 0:
            raise ValueError("sharpen and output_temperature must be positive")
        self.sharpen = sharpen
        self.output_temperature = output_temperature

    def _targets(self, probs: np.ndarray) -> np.ndarray:
        t = np.power(probs, self.sharpen)
        return (t / t.sum(1, keepdims=True)).astype(np.float32)

    def run(self, api, pool, budget, num_classes):
        idx, _, probs = self._gather(api, pool, budget)
        net = train_classifier(self._new_student(num_classes), pool[idx], self._targets(probs), epochs=self.epochs, seed=self.seed)
        student = TorchClassifier(net, temperature=self.output_temperature)
        return AttackResult(student, idx, len(idx), count_parameters(net))


class SelfTrainingAttack(SoftLabelAttack):
    """Soft-label distillation followed by pseudo-labelling of unqueried images.

    1. distil a first student on the queried images;
    2. train ``ensemble - 1`` extra students with different seeds;
    3. average the ensemble on every *unqueried* pool image (no extra API
       calls) and keep those whose confidence passes ``threshold``;
    4. fine-tune the first student on the union, giving pseudo-labels the
       weight ``pseudo_weight``.

    Only the first student is returned, so the parameter count is unchanged.
    """

    name = "self-training"

    def __init__(self, *, threshold: float = 0.8, pseudo_weight: float = 0.5, ensemble: int = 3, **kwargs) -> None:
        super().__init__(**kwargs)
        if not 0 < threshold <= 1:
            raise ValueError("threshold must lie in (0, 1]")
        if ensemble < 1:
            raise ValueError("ensemble must contain at least one student")
        self.threshold = threshold
        self.pseudo_weight = pseudo_weight
        self.ensemble = ensemble

    def run(self, api, pool, budget, num_classes):
        idx, _, probs = self._gather(api, pool, budget)
        targets = self._targets(probs)
        images = pool[idx]
        members = [
            train_classifier(self._new_student(num_classes, 1000 * k), images, targets, epochs=self.epochs, seed=self.seed + 1000 * k)
            for k in range(self.ensemble)
        ]
        student = members[0]
        unused = np.setdiff1d(np.arange(len(pool)), idx)
        n_pseudo = 0
        if len(unused):
            avg = np.mean([TorchClassifier(m).predict_proba(pool[unused]) for m in members], axis=0)
            keep = avg.max(1) >= self.threshold
            n_pseudo = int(keep.sum())
            if n_pseudo:
                pseudo = np.square(avg[keep])
                pseudo /= pseudo.sum(1, keepdims=True)
                x = np.concatenate([images, pool[unused[keep]]])
                y = np.concatenate([targets, pseudo.astype(np.float32)])
                w = np.concatenate([np.ones(len(images)), np.full(n_pseudo, self.pseudo_weight)])
                train_classifier(student, x, y, epochs=max(1, self.epochs // 2), sample_weight=w, lr=5e-4, seed=self.seed + 7)
        result = TorchClassifier(student, temperature=self.output_temperature)
        return AttackResult(result, idx, len(idx), count_parameters(student), {"n_pseudo": n_pseudo})


ATTACKS = {cls.name: cls for cls in (HardLabelAttack, SoftLabelAttack, SelfTrainingAttack)}


def make_attack(name: str, **kwargs) -> _BaseAttack:
    try:
        return ATTACKS[name](**kwargs)
    except KeyError:
        raise ValueError(f"unknown attack {name!r}; choose from {sorted(ATTACKS)}") from None
