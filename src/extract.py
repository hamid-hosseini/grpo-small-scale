"""Answer extraction and scoring for completions in format A:
<think> reasoning </think> <answer> number </answer>.

Strict: the completion has exactly one <answer>...</answer> block whose content
contains exactly one number; that number is the answer. Lenient: the last number
anywhere in the completion. Both are compared with the integer reference by exact
decimal equality, so 72, 72.0 and $72 all equal 72. Known limitations (numbers in
words, space-separated thousands, scientific notation, "3/4", "1.5 million") are
kept as expected-failure tests in tests/test_extract.py.
"""

import re
from decimal import Decimal

# Optional minus and dollar sign; digits with thousands commas (1,080) or without;
# optional decimal part. A trailing period is not matched, so "72." reads as 72.
NUMBER = re.compile(r"-?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def parse_number(token):
    """Decimal value of a token matched by NUMBER."""
    return Decimal(token.replace("$", "").replace(",", ""))


def extract_strict(completion):
    """Number inside the single <answer> block, or None if the format is not met."""
    blocks = ANSWER_BLOCK.findall(completion)
    if len(blocks) != 1:
        return None
    numbers = NUMBER.findall(blocks[0])
    if len(numbers) != 1:
        return None
    return parse_number(numbers[0])


def extract_lenient(completion):
    """Last number anywhere in the completion, or None if there is none."""
    numbers = NUMBER.findall(completion)
    return parse_number(numbers[-1]) if numbers else None


def is_correct(prediction, gold):
    """True if an extracted Decimal equals the integer reference exactly."""
    return prediction is not None and prediction == Decimal(gold)