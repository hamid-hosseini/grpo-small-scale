"""Reward functions for GRPO, in TRL's reward-function form: each receives the
batch's completions plus dataset columns as keyword arguments (here `gold`) and
returns one float per completion. TRL logs each function separately.

correctness_reward
    1.0 if the last number in the completion equals the reference (lenient
    extraction), else 0.0. Independent of format.
format_reward
    1.0 if the completion is exactly one non-empty <think> block followed by
    exactly one <answer> block that strict extraction can parse, with only
    whitespace around them, else 0.0.
strict_correctness_reward
    1.0 if strict extraction equals the reference. Trained with weight 0: logged,
    never optimized. It separates "learned the format" from "answers correctly
    in the format".

The weights live in config/grpo.yaml, in the order of REWARD_FUNCTIONS.
"""

import re

from src.extract import extract_lenient, extract_strict, is_correct

FORMAT = re.compile(r"\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*", re.DOTALL)
TAGS = ("<think>", "</think>", "<answer>", "</answer>")


def _text(completion):
    """Completion text from TRL's conversational form ([{'role', 'content'}]) or a string."""
    return completion[0]["content"] if isinstance(completion, list) else completion


def is_formatted(text):
    """Format A exactly: one non-empty think block, then one strictly parseable answer block."""
    if any(text.count(tag) != 1 for tag in TAGS):
        return False
    match = FORMAT.fullmatch(text)
    return (match is not None and match.group(1).strip() != ""
            and extract_strict(text) is not None)


def correctness_reward(completions, gold, **kwargs):
    return [float(is_correct(extract_lenient(_text(c)), g))
            for c, g in zip(completions, gold, strict=True)]


def format_reward(completions, **kwargs):
    return [float(is_formatted(_text(c))) for c in completions]


def strict_correctness_reward(completions, gold, **kwargs):
    return [float(is_correct(extract_strict(_text(c)), g))
            for c, g in zip(completions, gold, strict=True)]


REWARD_FUNCTIONS = [correctness_reward, format_reward, strict_correctness_reward]