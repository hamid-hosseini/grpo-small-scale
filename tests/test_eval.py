"""Tests for the evaluation harness: the fixed split, scoring and bootstrap intervals."""

from pathlib import Path

import pytest

from src.data import (build_messages, fingerprint, load_config, load_splits,
                      normalize_question, parse_gold)
from src.evaluate import bootstrap_ci, paired_bootstrap_ci, score, summarize

BASE_CONFIG = Path(__file__).resolve().parent.parent / "config" / "base.yaml"

# Measured on 2026-11-29 at dataset revision 740312a, split seed 0, 500 validation
# problems. A different dataset version or a different split changes it.
FINGERPRINT = "d4e9e50eabab8e4c4706ee823cfe4909bd741f146f9d07d7cf80ad37f45565fa"


@pytest.fixture(scope="module")
def splits():
    c = load_config(BASE_CONFIG)
    return load_splits(c["dataset_revision"], c["val_size"], c["split_seed"])


def test_split_sizes(splits):
    assert [len(splits[k]) for k in ("train", "val", "test")] == [6973, 500, 1319]
    assert splits["dropped_train_in_test"] == 0


def test_no_question_in_two_sets(splits):
    sets = {k: {normalize_question(r["question"]) for r in splits[k]}
            for k in ("train", "val", "test")}
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]


def test_data_and_split_are_the_recorded_ones(splits):
    assert fingerprint(splits) == FINGERPRINT


def test_parse_gold():
    assert parse_gold("48 + 24 = 72\n#### 1,080") == 1080
    assert parse_gold("#### -7") == -7
    with pytest.raises(ValueError):
        parse_gold("#### 1\n#### 2")
    with pytest.raises(ValueError):
        parse_gold("#### 2.5")


def test_build_messages():
    assert build_messages("Q?", "S") == [{"role": "system", "content": "S"},
                                         {"role": "user", "content": "Q?"}]


def test_load_config_later_file_overrides(tmp_path):
    a = tmp_path / "a.yaml"
    a.write_text("x: 1\ny: 2\n")
    b = tmp_path / "b.yaml"
    b.write_text("y: 3\n")
    assert load_config(a, b) == {"x": 1, "y": 3}


def test_bootstrap_degenerate():
    assert bootstrap_ci([1] * 50) == [1.0, 1.0]
    assert bootstrap_ci([0] * 50) == [0.0, 0.0]


def test_bootstrap_matches_normal_approximation():
    lo, hi = bootstrap_ci([1] * 500 + [0] * 500)
    # Normal approximation: 0.5 +/- 1.96 * sqrt(0.25 / 1000) = 0.5 +/- 0.031
    assert 0.025 < 0.5 - lo < 0.037
    assert 0.025 < hi - 0.5 < 0.037


def test_bootstrap_is_seeded():
    v = [1, 0, 0, 1, 1] * 40
    assert bootstrap_ci(v) == bootstrap_ci(v)


def test_paired_bootstrap_basics():
    a = [0, 1] * 100
    assert paired_bootstrap_ci(a, a) == [0.0, 0.0]
    assert paired_bootstrap_ci([0] * 100, [1] * 100) == [1.0, 1.0]
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0, 1], [1])


def test_pairing_detects_a_gain_that_separate_intervals_miss():
    # b solves every problem a solves, plus 50 more out of 1,000.
    a = [1] * 600 + [0] * 400
    b = [1] * 650 + [0] * 350
    assert bootstrap_ci(a)[1] > bootstrap_ci(b)[0]  # the separate intervals overlap
    assert paired_bootstrap_ci(a, b)[0] > 0         # the paired interval excludes zero


def test_score_and_summarize():
    rows = [{"id": "t-0", "gold": 72}, {"id": "t-1", "gold": 5}, {"id": "t-2", "gold": 9}]
    completions = [
        {"text": "<think>x</think><answer>72</answer>", "finish_reason": "stop",
         "completion_tokens": 9},
        {"text": "<think>so the answer is 5", "finish_reason": "length",
         "completion_tokens": 1024},
        {"text": "<answer>8</answer>", "finish_reason": "stop", "completion_tokens": 4},
    ]
    records = score(rows, completions)
    assert [r["strict_answer"] for r in records] == ["72", None, "8"]
    assert [r["strict_correct"] for r in records] == [True, False, False]
    assert [r["lenient_correct"] for r in records] == [True, True, False]
    m = summarize(records)
    assert m["n"] == 3
    assert m["strict_accuracy"]["value"] == pytest.approx(1 / 3)
    assert m["lenient_accuracy"]["value"] == pytest.approx(2 / 3)
    assert m["strict_parse_rate"]["value"] == pytest.approx(2 / 3)
    assert m["truncation_rate"]["value"] == pytest.approx(1 / 3)


def test_score_requires_matching_lengths():
    with pytest.raises(ValueError):
        score([{"id": "t-0", "gold": 1}], [])



def test_boxed_correct_and_gold_anywhere():
    from src.analysis import boxed_correct, gold_anywhere
    e = lambda text, gold=72: {"completion": text, "gold": gold}
    assert boxed_correct(e(r"so \boxed{72}."))
    assert boxed_correct(e(r"\boxed{70} wait, \boxed{\$72}"))      # the last box counts
    assert not boxed_correct(e(r"\boxed{48 + 24 = 72}"))           # several numbers
    assert not boxed_correct(e("72, no box"))
    assert gold_anywhere(e("48 + 24 = 72 clips, then 5"))
    assert not gold_anywhere(e("the answer is 71"))



def test_degeneracy_measures():
    from src.analysis import distinct_4gram_ratio, has_repeated_line
    assert distinct_4gram_ratio("a b c d e") == 1.0
    assert distinct_4gram_ratio("a b c d a b c d a b c d") == pytest.approx(4 / 9)
    assert distinct_4gram_ratio("too short") == 1.0
    assert has_repeated_line("x\nsame line\nsame line\nsame line\n")
    assert not has_repeated_line("same\nsame\nother")
