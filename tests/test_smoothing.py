"""The causal One Euro filter and the per-track pose smoother."""

import numpy as np
import pytest

from doorwatch.perception.smoothing import OneEuroFilter, PoseSmoother

DT = 1 / 30
CONF = np.full(17, 0.9)
BOX = np.array([0.0, 0.0, 150.0, 400.0])


@pytest.fixture
def one_euro(cfg):
    return cfg.perception.one_euro


def _filter(c) -> OneEuroFilter:
    return OneEuroFilter(c.min_cutoff, c.beta, c.d_cutoff)


def _smoother(cfg, max_gap: int = 3) -> PoseSmoother:
    return PoseSmoother(cfg.perception.one_euro, cfg.perception.min_keypoint_conf, max_gap)


def test_first_sample_passes_through(one_euro):
    x = np.array([12.5, -3.0])
    assert np.array_equal(_filter(one_euro).filter(x, DT), x)


def test_jitter_on_a_static_point_is_reduced(one_euro):
    noisy = 100.0 + np.random.default_rng(0).normal(0.0, 2.0, (300, 2))
    f = _filter(one_euro)
    out = np.array([f.filter(x, DT) for x in noisy])
    assert np.all(out[30:].std(axis=0) < 0.6 * noisy[30:].std(axis=0))


def test_ramp_is_followed_with_bounded_lag(one_euro):
    f = _filter(one_euro)
    lags = [150.0 * DT * i - f.filter(np.array([150.0 * DT * i]), DT)[0] for i in range(150)]
    assert all(0.0 <= lag < 8.0 for lag in lags)
    assert lags[-1] < 4.0


def test_scale_invariance(cfg):
    rng = np.random.default_rng(0)
    small, big = _smoother(cfg), _smoother(cfg)
    for i in range(60):
        kpts = rng.uniform(0, 100, (17, 2)) + 3.0 * i
        box = BOX + 3.0 * i
        a_kpts, a_box = small.update(1, kpts, CONF, box, DT)
        b_kpts, b_box = big.update(1, 2 * kpts, CONF, 2 * box, DT)
        assert np.array_equal(b_kpts, 2 * a_kpts)
        assert np.array_equal(b_box, 2 * a_box)


@pytest.mark.parametrize(("low_frames", "resets"), [(3, False), (4, True)])
def test_low_confidence_joint_is_raw_and_resets_after_the_gap(cfg, low_frames, resets):
    smoother = _smoother(cfg, max_gap=3)
    start = np.zeros((17, 2))
    moved = np.full((17, 2), 50.0)
    low = CONF.copy()
    low[0] = 0.1
    for _ in range(10):
        smoother.update(1, start, CONF, BOX, DT)
    for _ in range(low_frames):
        out, _ = smoother.update(1, moved, low, BOX, DT)
        assert np.array_equal(out[0], moved[0])
    out, _ = smoother.update(1, moved, CONF, BOX, DT)
    if resets:
        assert np.array_equal(out[0], moved[0])
    else:
        assert np.all(out[0] < moved[0])


def test_drop_forgets_the_track(cfg):
    smoother = _smoother(cfg)
    smoother.update(1, np.zeros((17, 2)), CONF, BOX, DT)
    smoother.drop(1)
    out, _ = smoother.update(1, np.ones((17, 2)), CONF, BOX, DT)
    assert np.array_equal(out, np.ones((17, 2)))
