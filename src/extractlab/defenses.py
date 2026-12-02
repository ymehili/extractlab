"""Output-perturbation defenses applied by the API before answering.

A defense maps the victim's clean probabilities ``(N, C)`` (and the query
images, should it need them) to the probabilities it actually serves. The
served label is always the argmax of the served probabilities, so a defense
that wants to keep labels intact must preserve the argmax.
"""
from __future__ import annotations

import hashlib

import numpy as np

__all__ = [
    "Defense",
    "NoDefense",
    "GaussianNoise",
    "TopK",
    "Rounding",
    "LabelFlip",
    "ReverseSigmoid",
    "Chain",
    "DEFENSES",
    "make_defense",
]


def _normalise(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


def _image_rng(images: np.ndarray, salt: int) -> list[np.random.Generator]:
    """One generator per image, keyed by its bytes.

    Repeating a query returns the same answer, so an attacker cannot average
    the noise away by asking the same question many times.
    """
    rngs = []
    for image in np.asarray(images, dtype=np.float32):
        digest = hashlib.blake2b(image.tobytes(), digest_size=8, key=salt.to_bytes(8, "little")).digest()
        rngs.append(np.random.default_rng(int.from_bytes(digest, "little")))
    return rngs


class Defense:
    name = "base"

    def apply(self, probs: np.ndarray, images: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={v!r}" for k, v in vars(self).items() if not k.startswith("_"))
        return f"{type(self).__name__}({fields})"


class NoDefense(Defense):
    name = "none"

    def apply(self, probs, images):
        return np.asarray(probs, dtype=np.float64)


class GaussianNoise(Defense):
    """Add Gaussian noise to the scores while keeping the top-1 label."""

    name = "noise"

    def __init__(self, sigma: float = 0.1, seed: int = 0) -> None:
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        self.sigma = sigma
        self.seed = seed

    def apply(self, probs, images):
        probs = np.asarray(probs, dtype=np.float64)
        out = np.empty_like(probs)
        top = probs.argmax(1)
        for i, rng in enumerate(_image_rng(images, self.seed)):
            row = np.clip(probs[i] + rng.normal(0, self.sigma, probs.shape[1]), 1e-6, None)
            # Re-impose the clean label by lifting it just above the runner-up.
            best = row.argmax()
            if best != top[i]:
                row[top[i]] = row[best] * 1.01
            out[i] = row
        return _normalise(out)


class TopK(Defense):
    """Reveal only the ``k`` highest scores and spread the rest uniformly."""

    name = "topk"

    def __init__(self, k: int = 1) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k

    def apply(self, probs, images):
        probs = np.asarray(probs, dtype=np.float64)
        c = probs.shape[1]
        k = min(self.k, c)
        out = np.zeros_like(probs)
        order = np.argsort(-probs, axis=1)
        rows = np.arange(len(probs))[:, None]
        kept = probs[rows, order[:, :k]]
        out[rows, order[:, :k]] = kept
        if k < c:
            rest = (1.0 - kept.sum(1, keepdims=True)) / (c - k)
            # Never let a hidden class tie with or beat the weakest revealed one.
            rest = np.minimum(rest, kept[:, -1:] * 0.999)
            out[rows, order[:, k:]] = rest
        return _normalise(out)


class Rounding(Defense):
    """Round scores to ``decimals`` places: cheap and label-preserving."""

    name = "round"

    def __init__(self, decimals: int = 1) -> None:
        if decimals < 0:
            raise ValueError("decimals must be non-negative")
        self.decimals = decimals

    def apply(self, probs, images):
        probs = np.asarray(probs, dtype=np.float64)
        out = np.round(probs, self.decimals)
        top = probs.argmax(1)
        rows = np.arange(len(probs))
        out[rows, top] = np.maximum(out[rows, top], out.max(1) + 10.0 ** -(self.decimals + 1))
        return _normalise(out)


class LabelFlip(Defense):
    """Deliberately serve a wrong label for a small, budgeted fraction of queries.

    The least confident predictions are flipped first: they are the most
    informative for an attacker (near decision boundaries) and the least
    reliable for honest users anyway. ``rate`` is the label error budget.
    """

    name = "flip"

    def __init__(self, rate: float = 0.08, seed: int = 0) -> None:
        if not 0 <= rate <= 1:
            raise ValueError("rate must lie in [0, 1]")
        self.rate = rate
        self.seed = seed

    def apply(self, probs, images):
        probs = np.asarray(probs, dtype=np.float64)
        out = probs.copy()
        n_flip = int(np.floor(self.rate * len(probs)))
        if n_flip == 0 or probs.shape[1] < 2:
            return _normalise(out)
        margin = np.sort(probs, 1)[:, -1] - np.sort(probs, 1)[:, -2]
        rngs = _image_rng(images, self.seed)
        for i in np.argsort(margin)[:n_flip]:
            first, second = np.argsort(-probs[i])[:2]
            row = out[i]
            row[first], row[second] = row[second], row[first]
            if row[first] == row[second]:
                row[second] += 1e-3 * (1 + rngs[i].random())
        return _normalise(out)


class ReverseSigmoid(Defense):
    """Lee et al.'s reverse-sigmoid perturbation, which preserves the argmax.

    Scores are pushed through ``beta * (sigmoid(gamma * logit(p)) - 0.5)`` and
    subtracted, which flattens gradients an attacker would learn from while
    leaving the ranking, and hence the label, unchanged for ``beta < 1``.
    """

    name = "reverse-sigmoid"

    def __init__(self, beta: float = 0.7, gamma: float = 0.4) -> None:
        if not 0 <= beta < 1 or gamma <= 0:
            raise ValueError("need 0 <= beta < 1 and gamma > 0")
        self.beta = beta
        self.gamma = gamma

    def apply(self, probs, images):
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1 - 1e-6)
        logit = np.log(p / (1 - p))
        perturbation = self.beta * (1.0 / (1.0 + np.exp(-self.gamma * logit)) - 0.5)
        out = np.clip(p - perturbation, 1e-9, None)
        top = p.argmax(1)
        rows = np.arange(len(p))
        out[rows, top] = np.maximum(out[rows, top], out.max(1) * 1.0001)
        return _normalise(out)


class Chain(Defense):
    """Apply several defenses one after another."""

    name = "chain"

    def __init__(self, *defenses: Defense) -> None:
        self.defenses = list(defenses)

    def apply(self, probs, images):
        for defense in self.defenses:
            probs = defense.apply(probs, images)
        return probs


DEFENSES = {cls.name: cls for cls in (NoDefense, GaussianNoise, TopK, Rounding, LabelFlip, ReverseSigmoid)}


def make_defense(spec: str) -> Defense:
    """Build a defense from a compact string such as ``"noise:sigma=0.2+flip"``.

    ``+`` chains defenses; ``name:key=value,key=value`` passes parameters.
    """
    parts = [part.strip() for part in spec.split("+") if part.strip()]
    if not parts:
        return NoDefense()
    built = []
    for part in parts:
        name, _, params = part.partition(":")
        cls = DEFENSES.get(name)
        if cls is None:
            raise ValueError(f"unknown defense {name!r}; choose from {sorted(DEFENSES)}")
        kwargs = {}
        for item in filter(None, params.split(",")):
            key, _, value = item.partition("=")
            kwargs[key.strip()] = _parse_number(value.strip())
        built.append(cls(**kwargs))
    return built[0] if len(built) == 1 else Chain(*built)


def _parse_number(text: str):
    try:
        return int(text)
    except ValueError:
        return float(text)
