"""extractlab: a small laboratory for model extraction attacks and defenses."""
from __future__ import annotations

__version__ = "0.1.0"

from .api import PredictionAPI, QueryBudgetExceeded
from .arena import Experiment, run_match, run_matrix
from .attacks import HardLabelAttack, SelfTrainingAttack, SoftLabelAttack, make_attack
from .defenses import GaussianNoise, LabelFlip, NoDefense, ReverseSigmoid, Rounding, TopK, make_defense
from .detection import DiversityMonitor, ExtractionAlarm, PradaDetector
from .metrics import fidelity_report, label_agreement, probability_agreement
from .models import SklearnVictim, StudentCNN, TorchClassifier, train_victim

__all__ = [
    "__version__",
    "PredictionAPI",
    "QueryBudgetExceeded",
    "Experiment",
    "run_match",
    "run_matrix",
    "HardLabelAttack",
    "SoftLabelAttack",
    "SelfTrainingAttack",
    "make_attack",
    "NoDefense",
    "GaussianNoise",
    "TopK",
    "Rounding",
    "LabelFlip",
    "ReverseSigmoid",
    "make_defense",
    "PradaDetector",
    "DiversityMonitor",
    "ExtractionAlarm",
    "fidelity_report",
    "label_agreement",
    "probability_agreement",
    "SklearnVictim",
    "StudentCNN",
    "TorchClassifier",
    "train_victim",
]
