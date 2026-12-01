"""Tests for the reward-hacking detector in src/analysis.py, on synthetic curves whose
answer is known: per-update reward means that change linearly from start to end, plus noise."""

import random

from src.analysis import detect_hacking, moving_average


def curves(n=435, correctness=(0.4, 0.4), fmt=(0.0, 0.0), noise=0.05, seed=0):
    rng = random.Random(seed)

    def lerp(a, b, i):
        return a + (b - a) * i / (n - 1)

    corr = [lerp(*correctness, i) + rng.gauss(0, noise) for i in range(n)]
    form = [lerp(*fmt, i) + rng.gauss(0, noise) for i in range(n)]
    return [c + f for c, f in zip(corr, form)], corr


def test_flags_a_format_driven_rise():
    total, corr = curves(fmt=(0.0, 0.5))
    assert detect_hacking(total, corr)["flagged"]


def test_ignores_a_correctness_driven_rise():
    total, corr = curves(correctness=(0.4, 0.6))
    assert not detect_hacking(total, corr)["flagged"]


def test_ignores_flat_curves():
    total, corr = curves()
    assert not detect_hacking(total, corr)["flagged"]


def test_ignores_a_rise_led_by_correctness_with_some_format():
    total, corr = curves(correctness=(0.4, 0.6), fmt=(0.0, 0.1))
    assert not detect_hacking(total, corr)["flagged"]


def test_moving_average():
    assert moving_average([1, 2, 3, 4], 2) == [1.0, 1.5, 2.5, 3.5]