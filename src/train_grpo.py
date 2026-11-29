"""GRPO training with TRL 0.18.2, PEFT LoRA and vLLM in colocate mode.

Run from the repository root; the Makefile targets wrap this. For example:
  python -m src.train_grpo --config config/base.yaml config/grpo.yaml \
      --run grpo_0.5b --output-root /projects/ImaniLab/hosseini.ha/grpo-small-scale/runs

Writes under <output-root>/<run>/: checkpoints/ (LoRA adapters every save_steps
steps, and checkpoints/final at the end) and completions.jsonl (every completion
TRL scored, with its rewards and the number of updates made before it was
generated). Writes into the repository: results/runs/<run>/train_log.json, with
the settings, TRL's per-step log and the run's outcome, also when training fails.

With --logprob-check N, the run also samples one completion for each of N training
prompts from TRL's vLLM engine before and after training, and compares the
log-probs of the sampled tokens under vLLM, the trainer (adapter on) and the base
model (adapter off). Written to results/runs/<run>/logprob_check.json.
"""

import argparse
import json
import os
import random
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


def logprob_gap(trainer, tokenizer, conversations, max_tokens):
    """Push the current weights into TRL's vLLM engine, as TRL does before each
    generation, sample one completion per prompt at temperature 1.0 with no top-p
    or top-k, and compare the per-token log-probs of the sampled tokens under vLLM,
    the trainer with its adapter, and the base model without it. vLLM 0.8.5 returns
    log-probs computed from the raw logits, which at temperature 1.0 with no
    filtering are the probabilities it sampled from."""
    import torch
    from vllm import SamplingParams

    trainer._move_model_to_vllm()
    prompts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
               for c in conversations]
    params = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=max_tokens,
                            logprobs=0)
    outputs = trainer.llm.generate(prompts, sampling_params=params, use_tqdm=False)
    model = trainer.accelerator.unwrap_model(trainer.model)
    was_training = model.training
    model.eval()

    def token_logprobs(ids, n_prompt):
        x = torch.tensor([ids], device=model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits[0, n_prompt - 1:-1].float()
        return torch.log_softmax(logits, dim=-1).gather(1, x[0, n_prompt:, None]).squeeze(1).cpu()

    vt, tb, vb = [], [], []
    for o in outputs:
        c = o.outputs[0]
        if not c.token_ids:
            continue
        ids, n_prompt = list(o.prompt_token_ids) + list(c.token_ids), len(o.prompt_token_ids)
        vllm_lp = torch.tensor([lp[t].logprob for lp, t in zip(c.logprobs, c.token_ids)])
        trainer_lp = token_logprobs(ids, n_prompt)
        with model.disable_adapter():
            base_lp = token_logprobs(ids, n_prompt)
        vt.append(trainer_lp - vllm_lp)
        tb.append(trainer_lp - base_lp)
        vb.append(vllm_lp - base_lp)
    model.train(was_training)

    d_vt, d_tb, d_vb = torch.cat(vt), torch.cat(tb), torch.cat(vb)

    def stats(d):
        return {"mean": d.mean().item(), "std": d.std().item(),
                "mean_abs": d.abs().mean().item(), "max_abs": d.abs().max().item()}

    ratio = torch.tensor([d.sum().item() for d in vt]).exp()
    q = torch.quantile(ratio, torch.tensor([0.05, 0.5, 0.95]))
    corr = torch.corrcoef(torch.stack([d_vb, d_tb]))[0, 1].item() if d_tb.std() > 0 else None
    return {
        "sequences": len(vt), "tokens": d_vt.numel(),
        "trainer_minus_vllm": stats(d_vt),
        "trainer_minus_base": stats(d_tb),
        "vllm_minus_base": stats(d_vb),
        "sequence_ratio_trainer_over_vllm": {"p05": q[0].item(), "median": q[1].item(),
                                             "p95": q[2].item()},
        "corr_vllm_movement_vs_trainer_movement": corr,
    }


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
    parser.add_argument("--logprob-check", type=int, metavar="N",
                        help="compare vLLM, trainer and base log-probs on N training prompts "
                             "before and after training")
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
    check = None
    if args.logprob_check:
        check_rows = random.Random(0).sample(rows, args.logprob_check)
        check_prompts = [r["prompt"] for r in check_rows]
        check = {"prompt_ids": [r["id"] for r in check_rows],
                 "before_training": logprob_gap(trainer, tokenizer, check_prompts,
                                                cfg["max_completion_length"])}
    start = time.perf_counter()
    try:
        output = trainer.train()
        trainer.save_model(str(run_dir / "checkpoints" / "final"))
        if check is not None:
            check["after_training"] = logprob_gap(trainer, tokenizer, check_prompts,
                                                  cfg["max_completion_length"])
            check["updates_between"] = trainer.state.global_step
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
        if check is not None:
            (log_dir / "logprob_check.json").write_text(json.dumps(check, indent=1) + "\n")
        print(f"{record['status']}: {record['global_step']} steps in {record['wall_seconds']} s; "
              f"log in {log_dir / 'train_log.json'}")


if __name__ == "__main__":
    main()