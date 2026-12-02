"""End-to-end experiments: one attack against one defense, or a full matrix."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .api import PredictionAPI
from .attacks import make_attack
from .data import Split, split_dataset
from .defenses import NoDefense, make_defense
from .metrics import DefenseReport, FidelityReport, defense_report, fidelity_report
from .models import Classifier, train_victim

__all__ = ["Experiment", "MatchResult", "run_match", "run_matrix", "format_table"]


@dataclass
class Experiment:
    """A victim trained on a split, reused across every match for fairness."""

    split: Split
    victim: Classifier
    budget: int = 300
    seed: int = 0

    @classmethod
    def from_dataset(cls, name: str = "digits", *, budget: int = 300, seed: int = 0, victim_epochs: int = 30, **sizes) -> "Experiment":
        split = split_dataset(name, seed=seed, **sizes)
        victim = train_victim(split.victim_x, split.victim_y, split.num_classes, epochs=victim_epochs, seed=seed)
        return cls(split, victim, budget, seed)

    def victim_accuracy(self) -> float:
        return float((self.victim.predict_proba(self.split.test_x).argmax(1) == self.split.test_y).mean())


@dataclass
class MatchResult:
    attack: str
    defense: str
    undefended: FidelityReport
    defended: FidelityReport
    defense_report: DefenseReport
    n_queries: int
    n_parameters: int
    seconds: float
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        out = asdict(self)
        out["undefended"] = self.undefended.as_dict()
        out["defended"] = self.defended.as_dict()
        out["defense_report"] = self.defense_report.as_dict()
        return out


def _one_run(exp: Experiment, attack_name: str, defense, attack_kwargs: dict):
    api = PredictionAPI(exp.victim, defense, budget=exp.budget)
    attack = make_attack(attack_name, seed=exp.seed, **attack_kwargs)
    result = attack.run(api, exp.split.pool_x, exp.budget, exp.split.num_classes)
    if result.n_queries > exp.budget:
        raise AssertionError("attack exceeded its query budget")
    teacher = exp.victim.predict_proba(exp.split.test_x)
    student = result.student.predict_proba(exp.split.test_x)
    return fidelity_report(teacher, student, exp.split.test_y), result


def run_match(exp: Experiment, attack: str, defense: str = "none", *, attack_kwargs: dict | None = None) -> MatchResult:
    """Run ``attack`` twice (without and with ``defense``) and score both sides."""
    attack_kwargs = attack_kwargs or {}
    started = time.perf_counter()
    defense_obj = make_defense(defense)
    clean_fid, _ = _one_run(exp, attack, NoDefense(), attack_kwargs)
    if defense in ("", "none"):
        defended_fid, result = clean_fid, _
    else:
        defended_fid, result = _one_run(exp, attack, defense_obj, attack_kwargs)
    # Service quality is measured on the hidden test set, i.e. honest traffic.
    clean = exp.victim.predict_proba(exp.split.test_x)
    served = defense_obj.apply(clean, exp.split.test_x)
    report = defense_report(clean, served, clean_fid, defended_fid)
    return MatchResult(
        attack=attack,
        defense=defense or "none",
        undefended=clean_fid,
        defended=defended_fid,
        defense_report=report,
        n_queries=result.n_queries,
        n_parameters=result.n_parameters,
        seconds=round(time.perf_counter() - started, 2),
        extra=result.extra,
    )


def run_matrix(exp: Experiment, attacks: list[str], defenses: list[str], *, attack_kwargs: dict | None = None, out: str | Path | None = None) -> list[MatchResult]:
    results = [run_match(exp, a, d, attack_kwargs=attack_kwargs) for a in attacks for d in defenses]
    if out is not None:
        payload = {
            "dataset": exp.split.summary(),
            "victim_accuracy": exp.victim_accuracy(),
            "budget": exp.budget,
            "seed": exp.seed,
            "results": [r.as_dict() for r in results],
        }
        Path(out).write_text(json.dumps(payload, indent=2, default=_json_default))
    return results


def _json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(f"cannot serialise {type(value).__name__}")


def format_table(results: list[MatchResult]) -> str:
    header = f"{'attack':<14}{'defense':<26}{'LA':>7}{'PA':>7}{'score':>8}{'LER':>7}{'SQ':>7}{'def.':>7}"
    lines = [header, "-" * len(header)]
    for r in results:
        d, rep = r.defended, r.defense_report
        lines.append(
            f"{r.attack:<14}{r.defense[:25]:<26}{d.label_agreement:>7.3f}{d.probability_agreement:>7.3f}"
            f"{d.attack_score:>8.3f}{rep.label_error_rate:>7.3f}{rep.service_quality:>7.3f}{rep.defense_score:>7.3f}"
        )
    return "\n".join(lines)
