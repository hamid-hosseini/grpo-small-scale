"""Tests for src/reward.py."""

import pytest

from src.reward import (correctness_reward, format_reward, is_formatted,
                        strict_correctness_reward)

GOOD = "<think>48 + 24 = 72</think>\n<answer>72</answer>"


def chat(text):
    return [{"role": "assistant", "content": text}]


FORMAT_CASES = [
    ("exact", GOOD, True),
    ("whitespace around and between", "\n <think> x </think>  <answer> 72 </answer>\n", True),
    ("unit word in answer", "<think>x</think><answer>72 clips</answer>", True),
    ("empty think", "<think> </think><answer>72</answer>", False),
    ("no think", "<answer>72</answer>", False),
    ("text before think", "Sure! <think>x</think><answer>72</answer>", False),
    ("text after answer", "<think>x</think><answer>72</answer> Done.", False),
    ("text between blocks", "<think>x</think> so <answer>72</answer>", False),
    ("answer before think", "<answer>72</answer><think>x</think>", False),
    ("two think blocks", "<think>a</think><think>b</think><answer>72</answer>", False),
    ("answer nested in think", "<think>x <answer>72</answer></think>", False),
    ("several numbers in answer", "<think>x</think><answer>48 + 24 = 72</answer>", False),
    ("answer in words", "<think>x</think><answer>seventy-two</answer>", False),
    ("unclosed answer", "<think>x</think><answer>72", False),
]


@pytest.mark.parametrize("name,text,expected", FORMAT_CASES, ids=[c[0] for c in FORMAT_CASES])
def test_is_formatted(name, text, expected):
    assert is_formatted(text) is expected


def test_rewards_are_independent():
    # All four combinations: correct and formatted, correct only, formatted only, neither.
    texts = [GOOD, "The answer is 72.", "<think>x</think><answer>71</answer>", "I am not sure."]
    completions = [chat(t) for t in texts]
    gold = [72] * 4
    assert correctness_reward(completions, gold) == [1.0, 1.0, 0.0, 0.0]
    assert format_reward(completions) == [1.0, 0.0, 1.0, 0.0]
    assert strict_correctness_reward(completions, gold) == [1.0, 0.0, 0.0, 0.0]


def test_accepts_plain_strings_and_extra_columns():
    assert correctness_reward([GOOD], [72], prompts=["p"], id=["t-0"]) == [1.0]
    assert format_reward([GOOD], gold=[72], prompts=["p"]) == [1.0]


def test_strict_correctness_does_not_require_the_think_block():
    # The same definition as strict accuracy in evaluation: only the answer block matters.
    assert strict_correctness_reward([chat("<answer>72</answer>")], [72]) == [1.0]


def test_lengths_must_match():
    with pytest.raises(ValueError):
        correctness_reward([chat(GOOD)], [72, 5])