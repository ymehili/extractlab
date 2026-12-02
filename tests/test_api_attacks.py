import numpy as np
import pytest

from extractlab import PredictionAPI, QueryBudgetExceeded
from extractlab.arena import Experiment, run_match
from extractlab.attacks import make_attack, query_api
from extractlab.defenses import LabelFlip
from extractlab.metrics import label_agreement


class FixedVictim:
    def __init__(self, reply):
        self.reply = reply

    def predict_proba(self, images):
        return np.repeat(self.reply[None], len(images), 0)


def test_api_enforces_budget(victim, split):
    api = PredictionAPI(victim, budget=10)
    api.query(split.pool_x[:6])
    assert api.remaining == 4
    with pytest.raises(QueryBudgetExceeded):
        api.query(split.pool_x[:5])
    assert api.used == 6


def test_api_labels_match_served_probabilities(victim, split):
    reply = PredictionAPI(victim, LabelFlip(0.2), budget=100).query(split.pool_x[:100])
    assert np.array_equal(reply["labels"], reply["probabilities"].argmax(1))


@pytest.mark.parametrize("bad", [np.array([np.nan, 1.0]), np.array([-0.5, 1.5]), np.array([0.0, 0.0])])
def test_query_api_rejects_corrupt_replies(bad):
    class Raw:
        def query(self, images):
            return {"labels": np.zeros(len(images), int), "probabilities": np.repeat(bad[None], len(images), 0)}

    with pytest.raises(ValueError):
        query_api(Raw(), np.zeros((3, 8, 8), np.float32))


def test_query_api_rejects_inconsistent_labels():
    class Liar:
        def query(self, images):
            return {"labels": np.zeros(len(images), int), "probabilities": np.tile([0.2, 0.8], (len(images), 1))}

    with pytest.raises(ValueError):
        query_api(Liar(), np.zeros((2, 8, 8), np.float32))


@pytest.mark.parametrize("name", ["hard", "soft", "self-training"])
def test_attacks_respect_budget_and_learn(name, victim, split):
    api = PredictionAPI(victim, budget=150)
    result = make_attack(name, epochs=40, seed=0).run(api, split.pool_x, 150, split.num_classes)
    assert result.n_queries == 150 == api.used
    agreement = label_agreement(victim.predict_proba(split.test_x), result.student.predict_proba(split.test_x))
    assert agreement > 0.7, f"{name} only reached {agreement:.2f}"


def test_output_temperature_keeps_predictions(victim, split):
    api = PredictionAPI(victim, budget=100)
    result = make_attack("soft", epochs=10, output_temperature=3.0).run(api, split.pool_x, 100, split.num_classes)
    sharp = result.student.module
    from extractlab.models import TorchClassifier

    plain = TorchClassifier(sharp).predict_proba(split.test_x)
    scaled = result.student.predict_proba(split.test_x)
    assert np.array_equal(plain.argmax(1), scaled.argmax(1))
    assert scaled.max(1).mean() < plain.max(1).mean()


def test_unknown_attack():
    with pytest.raises(ValueError):
        make_attack("telepathy")


def test_run_match_end_to_end(split, victim):
    exp = Experiment(split, victim, budget=120, seed=0)
    result = run_match(exp, "soft", "flip:rate=0.08", attack_kwargs={"epochs": 8})
    assert result.n_queries == 120
    assert result.defense_report.within_budget
    assert 0 <= result.defended.attack_score <= 1
    assert result.as_dict()["defense"] == "flip:rate=0.08"
