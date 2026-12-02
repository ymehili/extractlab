import numpy as np
import pytest

from extractlab import metrics as m


def test_identical_outputs_agree_perfectly(probs):
    assert m.label_agreement(probs, probs) == 1.0
    assert m.probability_agreement(probs, probs) == pytest.approx(1.0)
    assert np.allclose(m.js_divergence(probs, probs), 0.0, atol=1e-9)


def test_disjoint_outputs_have_zero_probability_agreement():
    p = np.eye(4)
    q = np.roll(np.eye(4), 1, axis=1)
    assert m.label_agreement(p, q) == 0.0
    assert m.probability_agreement(p, q) == pytest.approx(0.0, abs=1e-6)


def test_js_divergence_is_symmetric_and_bounded(probs):
    q = probs[::-1]
    a, b = m.js_divergence(probs, q), m.js_divergence(q, probs)
    assert np.allclose(a, b)
    assert (a >= 0).all() and (a <= np.log(2) + 1e-12).all()


def test_js_divergence_rejects_shape_mismatch(probs):
    with pytest.raises(ValueError):
        m.js_divergence(probs, probs[:, :5])


def test_rows_without_mass_are_rejected():
    with pytest.raises(ValueError):
        m.js_divergence(np.zeros((1, 3)), np.ones((1, 3)))


def test_suppression_is_clipped():
    assert m.suppression(0.9, 0.45) == pytest.approx(0.5)
    assert m.suppression(0.5, 0.9) == 0.0
    assert m.suppression(0.0, 0.0) == 0.0


def test_service_quality_combines_label_and_probability_retention(probs):
    assert m.service_quality(probs, probs) == pytest.approx(1.0)
    flipped = probs[:, ::-1]
    assert m.service_quality(probs, flipped) < 0.5


def test_defense_over_budget_scores_zero(probs):
    clean = m.fidelity_report(probs, probs)
    served = np.roll(probs, 1, axis=1)
    report = m.defense_report(probs, served, clean, clean, max_label_error=0.1)
    assert not report.within_budget
    assert report.defense_score == 0.0


def test_fidelity_report_accuracy(probs):
    labels = probs.argmax(1)
    report = m.fidelity_report(probs, probs, labels)
    assert report.student_accuracy == 1.0
    assert report.attack_score == pytest.approx(1.0)
