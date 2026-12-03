"""GSM8K loading, the fixed train / validation / test split, prompts and configs.

Held-out evaluation: the official test split (1,319 problems), used only for the
baseline and final evaluations. Validation: val_size problems from the train
split, for accuracy curves during training. Training pool: the rest of the train
split. A problem goes to validation if its seeded hash ranks among the val_size
smallest, so membership depends only on the question text and the seed, not on
row order, library versions or platform. Train questions that also appear in the
test split are dropped from the pool; at revision 740312a there are none.
"""

import hashlib
import re

import yaml
from datasets import load_dataset

DATASET = "openai/gsm8k"
CONFIG = "main"


def load_config(*paths):
    """Merge YAML files left to right; a later file overrides keys of an earlier one."""
    config = {}
    for path in paths:
        with open(path) as f:
            config.update(yaml.safe_load(f) or {})
    return config


def build_messages(question, system_prompt):
    """Chat messages for one problem: the fixed system prompt, then the question unchanged."""
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": question}]


def normalize_question(text):
    """Collapse runs of whitespace, so formatting differences cannot hide a duplicate."""
    return " ".join(text.split())


def parse_gold(solution):
    """Integer after the single '####' line of a GSM8K reference solution.

    At the pinned revision every final answer is an integer, and 93 of 8,792 use
    thousands separators (for example '1,080'), which are removed.
    """
    if solution.count("####") != 1:
        raise ValueError(f"expected exactly one '####' in {solution!r}")
    text = solution.split("####")[1].strip().replace(",", "")
    if not re.fullmatch(r"-?\d+", text):
        raise ValueError(f"final answer is not an integer: {text!r}")
    return int(text)


def _rank_key(seed, question):
    return hashlib.sha256(f"{seed}\n{normalize_question(question)}".encode()).hexdigest()


def load_splits(revision, val_size, seed):
    """Return {'train', 'val', 'test'} as lists of {'id', 'question', 'gold'},
    plus 'dropped_train_in_test', the number of train rows removed for overlap."""
    raw = load_dataset(DATASET, CONFIG, revision=revision)

    def rows(split):
        return [{"id": f"{split}-{i}", "question": r["question"], "gold": parse_gold(r["answer"])}
                for i, r in enumerate(raw[split])]

    test = rows("test")
    in_test = {normalize_question(r["question"]) for r in test}
    train_all = rows("train")
    train = [r for r in train_all if normalize_question(r["question"]) not in in_test]
    ranked = sorted(train, key=lambda r: _rank_key(seed, r["question"]))
    val_ids = {r["id"] for r in ranked[:val_size]}
    return {
        "train": [r for r in train if r["id"] not in val_ids],
        "val": [r for r in train if r["id"] in val_ids],
        "test": test,
        "dropped_train_in_test": len(train_all) - len(train),
    }



def fingerprint(splits):
    """SHA-256 over the ids, questions and gold answers of all three sets, in order.
    It changes if the dataset version or the split changes, so every result records it."""
    digest = hashlib.sha256()
    for name in ("train", "val", "test"):
        for r in splits[name]:
            digest.update(f"{r['id']}\t{r['question']}\t{r['gold']}\n".encode())
    return digest.hexdigest()




def download(config_sets):
    """Fetch everything the Makefile targets later load offline: each config set's model at
    its pinned revision, and GSM8K at its pinned revision, loaded once so that the datasets
    cache exists. Prints the data fingerprint, which must match tests/test_eval.py."""
    from huggingface_hub import snapshot_download

    for paths in config_sets:
        cfg = load_config(*paths)
        print("model:", snapshot_download(cfg["model"], revision=cfg["model_revision"]))
    cfg = load_config(*config_sets[0])
    splits = load_splits(cfg["dataset_revision"], cfg["val_size"], cfg["split_seed"])
    print("data fingerprint:", fingerprint(splits))


if __name__ == "__main__":
    download([["config/base.yaml"], ["config/base.yaml", "config/grpo_1.5b.yaml"]])