"""Measurements that inform or explain results.

Run from the repository root; the Makefile targets wrap these commands.

format-probe: on training prompts, sample several completions per prompt with the
training-time sampling settings, and measure (a) how often each part of the format
appears and (b) for groups of 4, 8 and 16 samples, the share of prompts whose group
disagrees on strict parsing or on lenient correctness. GRPO learns from differences
within a group, so (b) is the share of prompts that would give a non-zero format or
correctness signal at the first training step.
  python -m src.analysis format-probe --out results/runs/format_probe_0.5b.json
"""

import argparse
import json
import os
import random
import re
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from src.data import build_messages, fingerprint, load_config, load_splits
from src.env_check import check_environment
from src.extract import extract_lenient, extract_strict, is_correct

REPO = Path(__file__).resolve().parent.parent
PROBE_PROMPTS = 200
PROBE_SAMPLES = 16
PROBE_GROUP_SIZES = (4, 8, 16)
PROBE_SEED = 0
MAX_NEW_TOKENS = 1024  # the same cap as evaluation
MAX_MODEL_LEN = 2048
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
FEATURES = ("answer_tag", "strict_parse", "think_block", "boxed", "lenient_correct", "truncated")


def completion_features(text, finish_reason, gold):
    """Booleans describing one completion's format and correctness."""
    return {
        "answer_tag": "<answer>" in text,
        "strict_parse": extract_strict(text) is not None,
        "think_block": THINK_BLOCK.search(text) is not None,
        "boxed": "\\boxed" in text,
        "lenient_correct": is_correct(extract_lenient(text), gold),
        "truncated": finish_reason == "length",
    }


def group_signal(groups, key, size):
    """Share of groups whose first `size` members do not all agree on `key`."""
    return sum(len({f[key] for f in g[:size]}) > 1 for g in groups) / len(groups)


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args],
                          capture_output=True, text=True).stdout.strip()


def format_probe(args):
    versions = check_environment()
    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cfg = load_config(*(REPO / c for c in args.config))
    splits = load_splits(cfg["dataset_revision"], cfg["val_size"], cfg["split_seed"])
    rows = random.Random(PROBE_SEED).sample(splits["train"], PROBE_PROMPTS)
    conversations = [build_messages(r["question"], cfg["system_prompt"]) for r in rows]

    from vllm import LLM, SamplingParams

    llm = LLM(model=cfg["model"], revision=cfg["model_revision"], max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=0.85, seed=PROBE_SEED)
    params = SamplingParams(n=PROBE_SAMPLES, temperature=1.0, top_p=1.0, top_k=-1,
                            max_tokens=MAX_NEW_TOKENS)
    start = time.perf_counter()
    outputs = llm.chat(conversations, params)
    seconds = time.perf_counter() - start

    groups, examples = [], []
    for row, out in zip(rows, outputs, strict=True):
        feats = [completion_features(c.text, c.finish_reason, row["gold"]) for c in out.outputs]
        groups.append(feats)
        examples.append({"id": row["id"], "gold": row["gold"],
                         "completions": [c.text for c in out.outputs], "features": feats})
    flat = [f for g in groups for f in g]
    result = {
        "settings": {
            "model": cfg["model"], "revision": cfg["model_revision"], "config": args.config,
            "system_prompt": cfg["system_prompt"], "data_fingerprint": fingerprint(splits),
            "prompts": PROBE_PROMPTS, "samples_per_prompt": PROBE_SAMPLES,
            "prompt_selection": f"random.Random({PROBE_SEED}).sample of the training pool",
            "temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_new_tokens": MAX_NEW_TOKENS,
            "vllm_seed": PROBE_SEED, "generation_seconds": round(seconds, 1),
            "started_utc": started, "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "versions": versions,
        },
        "completion_counts": {k: sum(f[k] for f in flat) for k in FEATURES} | {"n": len(flat)},
        "group_signal": {
            str(s): {"strict_parse_varies": group_signal(groups, "strict_parse", s),
                     "lenient_correct_varies": group_signal(groups, "lenient_correct", s)}
            for s in PROBE_GROUP_SIZES},
        "examples": examples,
    }
    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1) + "\n")

    counts = result["completion_counts"]
    for k in FEATURES:
        print(f"{k}: {counts[k]} of {counts['n']} completions ({counts[k] / counts['n']:.4f})")
    for s, v in result["group_signal"].items():
        print(f"group size {s}: strict parse varies in {v['strict_parse_varies']:.3f} of prompts, "
              f"lenient correctness varies in {v['lenient_correct_varies']:.3f}")
    print(f"generation {seconds:.1f} s, written to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Measurements that inform or explain results.")
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("format-probe", help="format and signal rates under sampling")
    probe.add_argument("--config", nargs="+", default=["config/base.yaml"])
    probe.add_argument("--out", required=True, help="output JSON path, relative to the repository")
    args = parser.parse_args()
    if args.command == "format-probe":
        format_probe(args)


if __name__ == "__main__":
    main()