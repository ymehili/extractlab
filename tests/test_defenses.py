import numpy as np
import pytest

from extractlab import defenses as d

LABEL_PRESERVING = [
    d.NoDefense(),
    d.GaussianNoise(sigma=0.3),
    d.TopK(k=1),
    d.TopK(k=3),
    d.Rounding(decimals=1),
    d.Rounding(decimals=0),
    d.ReverseSigmoid(),
]


@pytest.mark.parametrize("defense", LABEL_PRESERVING, ids=repr)
def test_label_preserving_defenses_keep_argmax_and_simplex(defense, probs, images):
    out = defense.apply(probs, images)
    assert out.shape == probs.shape
    assert np.allclose(out.sum(1), 1.0)
    assert (out >= 0).all()
    assert np.array_equal(out.argmax(1), probs.argmax(1))


def test_noise_is_deterministic_per_image(probs, images):
    defense = d.GaussianNoise(sigma=0.2, seed=3)
    first = defense.apply(probs, images)
    again = defense.apply(probs, images)
    assert np.array_equal(first, again)
    other = d.GaussianNoise(sigma=0.2, seed=4).apply(probs, images)
    assert not np.allclose(first, other)


def test_topk_hides_the_tail(probs, images):
    out = d.TopK(k=2).apply(probs, images)
    tail = np.sort(out, 1)[:, :-2]
    assert np.allclose(tail, tail[:, :1])


def test_label_flip_respects_its_budget(probs, images):
    out = d.LabelFlip(rate=0.1).apply(probs, images)
    changed = (out.argmax(1) != probs.argmax(1)).mean()
    assert changed == pytest.approx(0.1)


def test_label_flip_targets_least_confident_rows(probs, images):
    out = d.LabelFlip(rate=0.05).apply(probs, images)
    flipped = out.argmax(1) != probs.argmax(1)
    sorted_p = np.sort(probs, 1)
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    assert margin[flipped].max() <= np.sort(margin)[flipped.sum() - 1] + 1e-12


def test_reverse_sigmoid_changes_scores(probs, images):
    out = d.ReverseSigmoid(beta=0.7, gamma=0.4).apply(probs, images)
    assert not np.allclose(out, probs)


def test_make_defense_parses_chains():
    chain = d.make_defense("noise:sigma=0.2 + flip:rate=0.05")
    assert isinstance(chain, d.Chain)
    assert chain.defenses[0].sigma == 0.2
    assert chain.defenses[1].rate == 0.05
    assert isinstance(d.make_defense("topk:k=2"), d.TopK)
    assert isinstance(d.make_defense(""), d.NoDefense)


def test_make_defense_rejects_unknown_names():
    with pytest.raises(ValueError):
        d.make_defense("magic")


@pytest.mark.parametrize("bad", [lambda: d.GaussianNoise(-1), lambda: d.TopK(0), lambda: d.LabelFlip(2), lambda: d.ReverseSigmoid(beta=1)])
def test_invalid_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        bad()
