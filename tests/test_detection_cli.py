import json

import numpy as np
import pytest

from extractlab import PredictionAPI
from extractlab.cli import build_parser, main
from extractlab.detection import DiversityMonitor, ExtractionAlarm, PradaDetector
from extractlab.selection import kcenter_selection, random_selection


def test_prada_needs_enough_samples(victim, split):
    detector = PradaDetector(victim, min_samples=1000)
    detector.observe(split.pool_x[:50])
    assert not detector.report().flagged
    assert detector.report().n_observed == 50


def test_prada_flags_duplicate_traffic(victim, split):
    detector = PradaDetector(victim, min_samples=10)
    repeated = np.repeat(split.pool_x[:2], 30, axis=0)
    detector.observe(repeated)
    assert detector.report().flagged


def test_prada_blocking_mode_refuses_service(victim, split):
    detector = PradaDetector(victim, min_samples=10, block=True)
    api = PredictionAPI(victim, budget=100, monitor=detector)
    with pytest.raises(ExtractionAlarm):
        api.query(np.repeat(split.pool_x[:2], 30, axis=0))


def test_diversity_monitor_separates_kcenter_from_random(split):
    pool = split.pool_x
    benign = DiversityMonitor(split.test_x)
    benign.observe(pool[random_selection(pool, 150, seed=0)])
    attacker = DiversityMonitor(split.test_x)
    attacker.observe(pool[kcenter_selection(pool, 150, seed=0)])
    assert attacker.statistic() > benign.statistic()


def test_parser_lists_commands():
    parser = build_parser()
    for command in ("list", "attack", "arena", "detect"):
        assert parser.parse_args([command]).command == command


def test_cli_list(capsys):
    assert main(["list"]) == 0
    assert "self-training" in capsys.readouterr().out


def test_cli_attack_json(capsys):
    assert main(["attack", "--budget", "60", "--epochs", "3", "--defense", "round:decimals=1", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_queries"] == 60
    assert payload["defense"] == "round:decimals=1"
