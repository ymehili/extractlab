import numpy as np
import pytest

from extractlab import selection as s
from extractlab.data import make_split


@pytest.mark.parametrize("strategy", sorted(s.SELECTORS))
def test_selectors_return_unique_in_range_indices(strategy, images):
    idx = s.select(strategy, images, 50, seed=0)
    assert len(idx) == 50
    assert len(np.unique(idx)) == 50
    assert idx.min() >= 0 and idx.max() < len(images)


@pytest.mark.parametrize("strategy", sorted(s.SELECTORS))
def test_selectors_are_deterministic(strategy, images):
    assert np.array_equal(s.select(strategy, images, 30, seed=5), s.select(strategy, images, 30, seed=5))


def test_selection_is_capped_at_pool_size(images):
    assert len(s.random_selection(images[:10], 100)) == 10


def test_kcenter_covers_better_than_random(images):
    def coverage(idx):
        flat = images.reshape(len(images), -1)
        d = ((flat[:, None, :] - flat[None, idx, :]) ** 2).sum(-1)
        return d.min(1).max()

    assert coverage(s.kcenter_selection(images, 20)) < coverage(s.random_selection(images, 20))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        s.random_selection(np.zeros((0, 8, 8)), 5)
    with pytest.raises(ValueError):
        s.kcenter_selection(np.zeros((5, 8, 8)), 0)
    with pytest.raises(ValueError):
        s.select("nope", np.zeros((5, 8, 8)), 1)


def test_split_is_disjoint_and_sized():
    x = np.arange(100 * 4, dtype=np.float32).reshape(100, 2, 2)
    y = np.arange(100) % 5
    split = make_split(x, y, victim=50, pool=30, seed=1)
    seen = np.concatenate([split.victim_x, split.pool_x, split.test_x]).reshape(100, -1)[:, 0]
    assert len(np.unique(seen)) == 100
    assert (len(split.victim_x), len(split.pool_x), len(split.test_x)) == (50, 30, 20)
    assert split.num_classes == 5


def test_split_rejects_oversized_requests():
    x = np.zeros((10, 2, 2), np.float32)
    with pytest.raises(ValueError):
        make_split(x, np.zeros(10), victim=8, pool=5)
