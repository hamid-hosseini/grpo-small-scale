"""GRPO training with TRL 0.18.2, PEFT LoRA and vLLM in colocate mode.

Run from the repository root; the Makefile targets wrap this. For example:
  python -m src.train_grpo --config config/base.yaml config/grpo.yaml \
      --run grpo_0.5b --output-root /projects/ImaniLab/hosseini.ha/grpo-small-scale/runs

Writes under <output-root>/<run>/: checkpoints/ (LoRA adapters every save_steps
steps, and checkpoints/final at the end) and completions.jsonl (every completion
TRL scored, with its rewards and the number of updates made before it was
generated). Writes into the repository: results/runs/<run>/train_log.json, with
the settings, TRL's per-step log and the run's outcome, also when training fails.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# TRL 0.18.2 reaches vLLM's model through llm_engine.model_executor, which vLLM
# 0.8.5's V1 engine creates only when its engine core runs in this process.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from src.data import build_messages, fingerprint, load_config, load_splits  # noqa: E402
from src.env_check import check_environment  # noqa: E402
from src.reward import REWARD_FUNCTIONS  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DATA_KEYS = ("dataset_revision", "split_seed", "val_size", "model", "model_revision",
             "system_prompt")


class CompletionLogger:
    """Weight-0 reward function that appends every scored completion to a JSONL file.
    TRL calls it with exactly the completions it scores, so the file matches training.
    It returns zeros, so it cannot affect the update."""

    def __init__(self, path, tokenizer):
        self.__name__ = "completion_logger"  # TRL names each reward by its __name__
        self.path, self.tokenizer, self.step = path, tokenizer, 0

    def __call__(self, completions, gold, **kwargs):
        scores = [f(completions=completions, gold=gold) for f in REWARD_FUNCTIONS]
        with open(self.path, "a") as f:
            for i, c in enumerate(completions):
                text = c[0]["content"]
                f.write(json.dumps({
                    "step": self.step, "id": kwargs["id"][i], "completion": text,
                    "tokens": len(self.tokenizer(text).input_ids),  # re-tokenized count
                    "correctness": scores[0][i], "format": scores[1][i],
                    "strict_correctness": scores[2][i],
                }) + "\n")
        return [0.0] * len(completions)


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args],
                          capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--run", required=True, help="run name, for example grpo_0.5b")
    parser.add_argument("--output-root", required=True,
                        help="folder for checkpoints and completions, outside the repository")
    parser.add_argument("--max-steps", type=int, help="stop after this many updates (trial runs)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing run of the same name")
    args = parser.parse_args()

    run_dir = Path(args.output_root) / args.run
    log_dir = REPO / "results" / "runs" / args.run
    for d in (run_dir, log_dir):
        if d.exists():
            if not args.overwrite:
                sys.exit(f"{d} exists; choose another --run or pass --overwrite")
            shutil.rmtree(d)
        d.mkdir(parents=True)

    versions = check_environment()
    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cfg = load_config(*(REPO / c for c in args.config))
    if len(cfg["reward_weights"]) != len(REWARD_FUNCTIONS):
        raise ValueError("reward_weights needs one weight per function in REWARD_FUNCTIONS")

    # vLLM's external_launcher joins a torch.distributed group. A plain python run
    # has no launcher to set these, so set them unless a launcher already did.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    for key, value in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1",
                       "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}.items():
        os.environ.setdefault(key, value)

    import torch
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    # Loading from the pinned snapshot's folder makes the trainer and TRL's vLLM
    # engine, which receives only this path, use exactly the same files.
    model_path = snapshot_download(cfg["model"], revision=cfg["model_revision"],
                                   local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    splits = load_splits(cfg["dataset_revision"], cfg["val_size"], cfg["split_seed"])
    rows = [{"prompt": build_messages(r["question"], cfg["system_prompt"]),
             "gold": r["gold"], "id": r["id"]} for r in splits["train"]]
    longest = max(len(tokenizer.apply_chat_template(r["prompt"], add_generation_prompt=True))
                  for r in rows)
    if longest > cfg["max_prompt_length"]:
        raise RuntimeError(f"longest training prompt has {longest} tokens; TRL would cut it "
                           f"to max_prompt_length {cfg['max_prompt_length']}")

    grpo_values = {k: v for k, v in cfg.items() if not k.startswith("lora_") and k not in DATA_KEYS}
    grpo_values["reward_weights"] = [*cfg["reward_weights"], 0.0]  # 0.0 for the logger
    if args.max_steps:
        grpo_values["max_steps"] = args.max_steps
    grpo_args = GRPOConfig(output_dir=str(run_dir / "checkpoints"), use_vllm=True,
                           vllm_mode="colocate", report_to="none", save_strategy="steps",
                           save_only_model=True, **grpo_values)
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                      lora_dropout=cfg["lora_dropout"],
                      target_modules=cfg["lora_target_modules"], task_type="CAUSAL_LM")
    logger = CompletionLogger(run_dir / "completions.jsonl", tokenizer)

    class StepCounter(TrainerCallback):
        def on_step_begin(self, args_, state, control, **kwargs):
            logger.step = state.global_step

    trainer = GRPOTrainer(model=model_path, reward_funcs=[*REWARD_FUNCTIONS, logger],
                          args=grpo_args, train_dataset=Dataset.from_list(rows),
                          peft_config=lora, callbacks=[StepCounter()])
    params = dict(trainer.model.named_parameters())
    base_before = {n: p.detach().cpu().clone() for n, p in params.items() if "lora_" not in n}

    record = {
        "settings": {
            "run": args.run, "config": args.config, "config_values": cfg,
            "model_path": model_path, "data_fingerprint": fingerprint(splits),
            "train_prompts": len(rows), "longest_prompt_tokens": longest,
            "base_dtype": str(next(iter(base_before.values())).dtype),
            "grpo_config": grpo_args.to_dict(), "lora": lora.to_dict(), "versions": versions,
            "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "started_utc": started,
        },
        "status": "running",
    }
    start = time.perf_counter()
    try:
        output = trainer.train()
        trainer.save_model(str(run_dir / "checkpoints" / "final"))
        record["status"] = "completed"
        record["train_metrics"] = output.metrics
    except Exception:
        record["status"] = "failed"
        record["error"] = traceback.format_exc()
        raise
    finally:
        # Measured, not asserted: TRL merges LoRA into the base weights before each
        # vLLM sync and unmerges after, and float rounding may not restore every bit.
        changed = {}
        for n, b in base_before.items():
            d = (params[n].detach().cpu().float() - b.float()).abs().max().item()
            if d > 0:
                changed[n] = d
        record.update({
            "wall_seconds": round(time.perf_counter() - start, 1),
            "global_step": trainer.state.global_step,
            "peak_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "base_tensors_changed": len(changed),
            "base_max_abs_change": max(changed.values(), default=0.0),
            "log_history": trainer.state.log_history,
        })
        (log_dir / "train_log.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
        print(f"{record['status']}: {record['global_step']} steps in {record['wall_seconds']} s; "
              f"log in {log_dir / 'train_log.json'}")


if __name__ == "__main__":
    main()