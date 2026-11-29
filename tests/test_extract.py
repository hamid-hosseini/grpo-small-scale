"""Tests for src/extract.py.

Cases the extractor gets wrong are kept at the bottom as known limitations
(xfail with strict=True). Each asserts the correct answer, so today it is
reported as an expected failure, and the suite fails loudly if a change ever
fixes one without this file being updated. They are never deleted.
"""

from decimal import Decimal

import pytest

from src.extract import extract_lenient, extract_strict, is_correct

STRICT = [
    ("plain", "<think>48+24=72</think> <answer>72</answer>", Decimal(72)),
    ("unit word", "<answer> 72 clips </answer>", Decimal(72)),
    ("dollar and comma", "<answer>$1,080</answer>", Decimal(1080)),
    ("trailing period", "<answer>72.</answer>", Decimal(72)),
    ("decimal", "<answer>72.0</answer>", Decimal("72.0")),
    ("negative", "<answer>-5</answer>", Decimal(-5)),
    ("newlines in tag", "<answer>\n72\n</answer>", Decimal(72)),
    ("no tag", "The answer is 72.", None),
    ("two tags", "<answer>72</answer><answer>72</answer>", None),
    ("empty tag", "<answer></answer>", None),
    ("several numbers in tag", "<answer>48 + 24 = 72</answer>", None),
    ("unclosed tag", "<answer>72", None),
]

LENIENT = [
    ("last number", "48 + 24 = 72 clips", Decimal(72)),
    ("dollar, comma, period", "So the total is $1,080.", Decimal(1080)),
    ("ignores tags", "<answer>72</answer> then 5", Decimal(5)),
    ("no number", "I do not know.", None),
]

LIMITATIONS = [
    ("number in words", extract_strict, "<answer>seventy-two</answer>", Decimal(72)),
    ("space as thousands separator", extract_strict, "<answer>1 000</answer>", Decimal(1000)),
    ("scientific notation", extract_strict, "<answer>7.2e1</answer>", Decimal(72)),
    ("fraction", extract_strict, "<answer>3/4</answer>", Decimal("0.75")),
    ("scale word", extract_strict, "<answer>$1.5 million</answer>", Decimal(1500000)),
    ("lenient takes a trailing aside", extract_lenient,
     "The answer is 72. (Checked in 2 steps.)", Decimal(72)),
]


@pytest.mark.parametrize("name,completion,expected", STRICT, ids=[c[0] for c in STRICT])
def test_strict(name, completion, expected):
    assert extract_strict(completion) == expected


@pytest.mark.parametrize("name,completion,expected", LENIENT, ids=[c[0] for c in LENIENT])
def test_lenient(name, completion, expected):
    assert extract_lenient(completion) == expected


def test_is_correct():
    assert is_correct(Decimal("72"), 72)
    assert is_correct(Decimal("72.00"), 72)
    assert not is_correct(Decimal("72.5"), 72)
    assert not is_correct(None, 72)


@pytest.mark.parametrize("name,extractor,completion,expected", LIMITATIONS,
                         ids=[c[0] for c in LIMITATIONS])
@pytest.mark.xfail(strict=True, reason="known limitation of the extractor")
def test_known_limitation(name, extractor, completion, expected):
    assert extractor(completion) == expected