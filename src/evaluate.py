"""Evaluate a model on a fixed GSM8K split with greedy decoding.

Run from the repository root; the Makefile targets wrap this. For example:
  python -m src.evaluate --split test --out results/baseline.json
  python -m src.evaluate --config config/base.yaml config/grpo_1.5b.yaml \
      --split test --out results/baseline_1.5b.json

Every evaluation uses the same settings: the config's system prompt plus the
question through the model's chat template, greedy decoding, at most 1,024 new
tokens, one completion per problem. The output JSON holds the settings, four
metrics with 95% percentile bootstrap intervals (10,000 resamples of problems,
seed 0), and one record per problem.
"""

import argparse
import json
import os
import random
import shutil
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from src.data import build_messages, fingerprint, load_config, load_splits
from src.env_check import check_environment
from src.extract import extract_lenient, extract_strict, is_correct

REPO = Path(__file__).resolve().parent.parent
MAX_NEW_TOKENS = 1024
MAX_MODEL_LEN = 2048  # checked below against the longest prompt actually built
GPU_MEMORY_UTILIZATION = 0.85
VLLM_SEED = 0
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0

METRICS = {
    "strict_accuracy": lambda r: r["strict_correct"],
    "lenient_accuracy": lambda r: r["lenient_correct"],
    "strict_parse_rate": lambda r: r["strict_answer"] is not None,
    "truncation_rate": lambda r: r["finish_reason"] == "length",
}


def _tail(resamples):
    # With 10,000 resamples the interval runs from the 251st to the 9,750th sorted
    # value, leaving 250 resampled values outside it on each side.
    return int(0.025 * resamples)


def bootstrap_ci(values, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """95% percentile bootstrap interval for the mean of a list of 0/1 values."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return [means[_tail(resamples)], means[resamples - 1 - _tail(resamples)]]


def paired_bootstrap_ci(a, b, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """95% percentile bootstrap interval for mean(b) - mean(a), where a[i] and b[i]
    are two models' 0/1 results on the same problem i. Problems are resampled
    together, so variation in problem difficulty cancels out of the difference."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs results on the same problems")
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(resamples):
        idx = rng.choices(range(n), k=n)
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return [diffs[_tail(resamples)], diffs[resamples - 1 - _tail(resamples)]]


def score(rows, completions):
    """One record per problem. completions[i] is a dict with 'text', 'finish_reason'
    and 'completion_tokens' for rows[i]."""
    records = []
    for row, c in zip(rows, completions, strict=True):
        strict = extract_strict(c["text"])
        lenient = extract_lenient(c["text"])
        records.append({
            "id": row["id"],
            "gold": row["gold"],
            "completion": c["text"],
            "strict_answer": None if strict is None else str(strict),
            "lenient_answer": None if lenient is None else str(lenient),
            "strict_correct": is_correct(strict, row["gold"]),
            "lenient_correct": is_correct(lenient, row["gold"]),
            "finish_reason": c["finish_reason"],
            "completion_tokens": c["completion_tokens"],
        })
    return records


def summarize(records):
    """Each metric's value and 95% bootstrap interval over the records."""
    summary = {"n": len(records)}
    for name, fn in METRICS.items():
        values = [int(fn(r)) for r in records]
        summary[name] = {"value": sum(values) / len(values), "ci95": bootstrap_ci(values)}
    return summary

def merge_adapter(base_name, base_revision, adapter, merge_root):
    """Merge a LoRA adapter into the base model in fp32, as TRL does before each vLLM
    sync, and save the result in bf16, the dtype vLLM ran during training. Returns
    the folder of the merged copy, which the caller deletes after evaluation."""
    import tempfile

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_path = snapshot_download(base_name, revision=base_revision, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merge_root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=merge_root))
    merged.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_path).save_pretrained(out)
    saved_dtype = json.loads((out / "config.json").read_text()).get("torch_dtype")
    if saved_dtype != "bfloat16":
        raise RuntimeError(f"merged model saved as {saved_dtype}, expected bfloat16")
    return out
    
def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args],
                          capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", nargs="+", default=["config/base.yaml"])
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--model", help="local model path; default: the config's model and revision")
    parser.add_argument("--adapter", help="LoRA adapter folder, merged into the config's base model "
                                          "for evaluation; the merged copy is deleted afterwards")
    parser.add_argument("--merge-dir", help="folder for the temporary merged model (with --adapter)")
    parser.add_argument("--out", required=True, help="output JSON path, relative to the repository")
    args = parser.parse_args()
    if args.adapter and (args.model or not args.merge_dir):
        parser.error("--adapter needs --merge-dir and cannot be combined with --model")

    versions = check_environment()
    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cfg = load_config(*(REPO / c for c in args.config))
    model = args.model or cfg["model"]
    revision = None if args.model else cfg["model_revision"]
    splits = load_splits(cfg["dataset_revision"], cfg["val_size"], cfg["split_seed"])
    rows = splits[args.split]
    conversations = [build_messages(r["question"], cfg["system_prompt"]) for r in rows]

    merged_dir = None
    if args.adapter:
        merged_dir = merge_adapter(cfg["model"], cfg["model_revision"], args.adapter,
                                   Path(args.merge_dir))
        model, revision = str(merged_dir), None
    try:
        from vllm import LLM, SamplingParams

        llm = LLM(model=model, revision=revision, max_model_len=MAX_MODEL_LEN,
                  gpu_memory_utilization=GPU_MEMORY_UTILIZATION, seed=VLLM_SEED)
        tokenizer = llm.get_tokenizer()
        prompt_tokens = max(len(tokenizer.apply_chat_template(c, add_generation_prompt=True))
                            for c in conversations)
        if prompt_tokens + MAX_NEW_TOKENS > MAX_MODEL_LEN:
            raise RuntimeError(f"longest prompt ({prompt_tokens} tokens) plus {MAX_NEW_TOKENS} "
                               f"new tokens exceeds max_model_len {MAX_MODEL_LEN}")
        start = time.perf_counter()
        outputs = llm.chat(conversations,
                           SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS))
        seconds = time.perf_counter() - start
    finally:
        if merged_dir is not None:
            shutil.rmtree(merged_dir)
    completions = [{"text": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
                    "completion_tokens": len(o.outputs[0].token_ids)} for o in outputs]
    records = score(rows, completions)

    result = {
        "settings": {
            "model": cfg["model"] if args.adapter else model,
            "revision": cfg["model_revision"] if args.adapter else revision,
            "adapter": args.adapter, "merge": "fp32 merge, saved as bf16" if args.adapter else None,
            "split": args.split, "config": args.config,
            "system_prompt": cfg["system_prompt"], "data_fingerprint": fingerprint(splits),
            "temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS,
            "max_model_len": MAX_MODEL_LEN, "longest_prompt_tokens": prompt_tokens,
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION, "vllm_seed": VLLM_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
            "generation_seconds": round(seconds, 1), "started_utc": started,
            "hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "versions": versions,
        },
        "metrics": summarize(records),
        "examples": records,
    }
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    m = result["metrics"]
    for name in METRICS:
        lo, hi = m[name]["ci95"]
        print(f"{name}: {m[name]['value']:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    print(f"n={m['n']}, generation {seconds:.1f} s, written to {out}")


if __name__ == "__main__":
    main()