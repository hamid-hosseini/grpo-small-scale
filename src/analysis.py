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
from collections import Counter
import json
import os
import random
import re
import statistics
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from src.data import build_messages, fingerprint, load_config, load_splits
from src.env_check import check_environment
from decimal import Decimal

from src.evaluate import paired_bootstrap_ci
from src.extract import NUMBER, extract_lenient, extract_strict, is_correct, parse_number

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

BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def boxed_correct(example):
    """The last \\boxed{...} holds exactly one number, and it equals the reference."""
    found = BOXED.findall(example["completion"])
    if not found:
        return False
    numbers = NUMBER.findall(found[-1])
    return len(numbers) == 1 and parse_number(numbers[0]) == Decimal(example["gold"])


def gold_anywhere(example):
    """The reference number appears anywhere in the completion. A loose upper bound:
    small numbers can appear by coincidence."""
    return any(parse_number(n) == Decimal(example["gold"])
               for n in NUMBER.findall(example["completion"]))


MEASURES = {
    "lenient_correct": lambda e: e["lenient_correct"],
    "strict_correct": lambda e: e["strict_correct"],
    "boxed_correct": boxed_correct,
    "boxed_used": lambda e: "\\boxed" in e["completion"],
    "gold_anywhere": gold_anywhere,
}


def compare(args):
    """Paired comparison of two evaluations of the same problems, on several measures."""
    a, b = (json.loads((REPO / f).read_text())["examples"] for f in (args.before, args.after))
    if [x["id"] for x in a] != [x["id"] for x in b]:
        raise ValueError("the evaluations do not cover the same problems in the same order")
    result = {"before": args.before, "after": args.after, "n": len(a), "measures": {}}
    for name, f in MEASURES.items():
        va, vb = [int(bool(f(x))) for x in a], [int(bool(f(x))) for x in b]
        result["measures"][name] = {
            "before": sum(va) / len(va), "after": sum(vb) / len(vb),
            "difference": (sum(vb) - sum(va)) / len(va),
            "paired_ci95": paired_bootstrap_ci(va, vb),
            "became_true": sum(x < y for x, y in zip(va, vb)),
            "became_false": sum(x > y for x, y in zip(va, vb)),
        }
    gains = [x for x, y in zip(a, b) if not x["lenient_correct"] and y["lenient_correct"]]
    result["lenient_gains"] = len(gains)
    result["lenient_gains_with_gold_already_present"] = sum(gold_anywhere(x) for x in gains)
    result["identical_completions"] = sum(x["completion"] == y["completion"] for x, y in zip(a, b))
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    for name, m in result["measures"].items():
        lo, hi = m["paired_ci95"]
        print(f"{name}: {m['before']:.4f} -> {m['after']:.4f} | diff {m['difference']:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}] | +{m['became_true']} / -{m['became_false']}")
    print(f"lenient gains: {result['lenient_gains']}, of which gold already present: "
          f"{result['lenient_gains_with_gold_already_present']}; identical completions: "
          f"{result['identical_completions']} of {result['n']}; written to {out}")


WINDOW = 50
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def distinct_4gram_ratio(text):
    """Distinct word 4-grams divided by all word 4-grams; lower means more repetitive."""
    words = text.split()
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return len(set(grams)) / len(grams) if grams else 1.0


def has_repeated_line(text, times=3):
    """Some non-empty line appears at least `times` times."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return any(c >= times for c in Counter(lines).values())


def generation_measures(rows):
    """The approved degeneracy measures over a list of logged completions."""
    n = len(rows)
    texts = [r["completion"] for r in rows]

    def mean(values):
        return sum(values) / n

    return {
        "completions": n,
        "mean_tokens": mean([r["tokens"] for r in rows]),
        "under_20_tokens": mean([r["tokens"] < 20 for r in rows]),
        "distinct_4gram_ratio": mean([distinct_4gram_ratio(t) for t in texts]),
        "repeated_line": mean([has_repeated_line(t) for t in texts]),
        "cjk": mean([CJK.search(t) is not None for t in texts]),
        "non_ascii_over_5pct": mean([sum(ord(c) > 127 for c in t) > 0.05 * max(len(t), 1)
                                     for t in texts]),
        "boxed": mean(["\\boxed" in t for t in texts]),
        "answer_tag": mean(["<answer>" in t for t in texts]),
        "think_tag": mean(["<think>" in t for t in texts]),
        "correctness_reward": mean([r["correctness"] for r in rows]),
        "format_reward": mean([r["format"] for r in rows]),
    }


def generations(args):
    """Degeneracy measures per window of WINDOW updates, for each run. Truncation comes
    from TRL's exact per-step clipped ratio, not from re-tokenized lengths."""
    result = {"window_updates": WINDOW, "runs": {}}
    for run in args.runs:
        rows = [json.loads(line) for line in open(Path(args.output_root) / run / "completions.jsonl")]
        log = json.loads((REPO / "results" / "runs" / run / "train_log.json").read_text())
        steps = [x for x in log["log_history"] if "loss" in x]
        last = max(r["step"] for r in rows) + 1
        windows = []
        for a in range(0, last, WINDOW):
            e = min(a + WINDOW, last)
            w = generation_measures([r for r in rows if a <= r["step"] < e])
            w["clipped_ratio"] = sum(x["completions/clipped_ratio"] for x in steps[a:e]) / (e - a)
            windows.append({"updates": [a, e - 1], **w})
        result["runs"][run] = windows
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    for run, windows in result["runs"].items():
        for w in windows:
            print(f"{run} {w['updates'][0]:>3}-{w['updates'][1]:>3} | tokens {w['mean_tokens']:.0f} "
                  f"| clipped {w['clipped_ratio']:.4f} | <20 {w['under_20_tokens']:.4f} "
                  f"| distinct4 {w['distinct_4gram_ratio']:.3f} | rep-line {w['repeated_line']:.4f} "
                  f"| cjk {w['cjk']:.4f} | non-ascii {w['non_ascii_over_5pct']:.4f} "
                  f"| boxed {w['boxed']:.3f} | answer {w['answer_tag']:.4f} "
                  f"| think {w['think_tag']:.4f} | correct {w['correctness_reward']:.3f}")
    print(f"written to {out}")


def kl_from_base(args):
    """Estimate KL(final policy || base) per token from the completions of the run's last
    two updates: the mean of log pi_final - log pi_base over their tokens. Those
    completions were sampled from the policy at most two updates before the final one,
    and are re-tokenized from their text."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_environment()
    cfg = load_config(*(REPO / c for c in args.config))
    run_dir = Path(args.output_root) / args.run
    rows = [json.loads(line) for line in open(run_dir / "completions.jsonl")]
    last = max(r["step"] for r in rows)
    rows = [r for r in rows if r["step"] >= last - 1]
    splits = load_splits(cfg["dataset_revision"], cfg["val_size"], cfg["split_seed"])
    questions = {r["id"]: r["question"] for r in splits["train"]}
    base_path = snapshot_download(cfg["model"], revision=cfg["model_revision"], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(base_path)
    model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.float32).cuda()
    model = PeftModel.from_pretrained(model, str(run_dir / "checkpoints" / "final")).eval()

    def token_logprobs(x, n_prompt):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits[0, n_prompt - 1:-1].float()
        return torch.log_softmax(logits, dim=-1).gather(1, x[0, n_prompt:, None]).squeeze(1).cpu()

    diffs = []
    for r in rows:
        prompt = tokenizer.apply_chat_template(
            build_messages(questions[r["id"]], cfg["system_prompt"]), add_generation_prompt=True)
        completion = tokenizer(r["completion"], add_special_tokens=False).input_ids
        if not completion:
            continue
        x = torch.tensor([prompt + completion], device="cuda")
        final_lp = token_logprobs(x, len(prompt))
        with model.disable_adapter():
            base_lp = token_logprobs(x, len(prompt))
        diffs.append(final_lp - base_lp)
    d = torch.cat(diffs)
    result = {"run": args.run, "from_generation_steps": [last - 1, last],
              "completions": len(diffs), "tokens": d.numel(),
              "kl_per_token_estimate": d.mean().item(),
              "kl_per_completion_estimate": sum(x.sum().item() for x in diffs) / len(diffs)}
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


def examples(args):
    """The same k test problems, chosen with random.Random(seed) before looking, across
    several evaluations."""
    evals = {f: json.loads((REPO / f).read_text())["examples"] for f in args.evals}
    ids = [x["id"] for x in next(iter(evals.values()))]
    chosen = random.Random(args.seed).sample(ids, args.k)
    result = {"seed": args.seed, "ids": chosen, "completions": {
        f: {x["id"]: {"gold": x["gold"], "lenient_correct": x["lenient_correct"],
                      "completion": x["completion"]} for x in ex if x["id"] in chosen}
        for f, ex in evals.items()}}
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"chosen test problems: {chosen}; written to {out}")


HACKING_WINDOW = 50
SMOOTHING = 25
MIN_FORMAT_UPDATES = 10  # below this many updates with any formatted completion, no correlation


def moving_average(values, k):
    """Trailing mean over the last k values (fewer at the start)."""
    return [sum(values[max(0, i - k + 1):i + 1]) / (i + 1 - max(0, i - k + 1))
            for i in range(len(values))]


def _window_gain(values, window, resamples, seed):
    """Mean of the last `window` values minus mean of the first `window`, with a 95%
    percentile bootstrap interval from resampling each window independently. Neighbouring
    updates are correlated, so this interval is narrower than the truth."""
    first, last = values[:window], values[-window:]
    rng = random.Random(seed)
    gain = sum(last) / len(last) - sum(first) / len(first)
    draws = sorted(sum(rng.choices(last, k=len(last))) / len(last)
                   - sum(rng.choices(first, k=len(first))) / len(first)
                   for _ in range(resamples))
    tail = int(0.025 * resamples)
    return gain, [draws[tail], draws[resamples - 1 - tail]]


def detect_hacking(total, correctness, window=HACKING_WINDOW, resamples=10_000, seed=0):
    """Flag reward hacking: total reward rose (the lower end of its gain's 95% interval is
    above zero) while correctness accounts for less than half of that gain. With equal
    reward weights the total gain is the correctness gain plus the format gain, so this
    means most of the increase came from something other than correctness."""
    total_gain, total_ci = _window_gain(total, window, resamples, seed)
    corr_gain, corr_ci = _window_gain(correctness, window, resamples, seed + 1)
    return {"total_gain": total_gain, "total_gain_ci95": total_ci,
            "correctness_gain": corr_gain, "correctness_gain_ci95": corr_ci,
            "flagged": total_ci[0] > 0 and corr_gain < 0.5 * total_gain}


def hacking(args):
    """Reward components over training for each run: the detector, the format-correctness
    correlation, and one figure with all components on the same axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = {"total reward": "reward",
              "correctness": "rewards/correctness_reward/mean",
              "format": "rewards/format_reward/mean",
              "strict correctness (weight 0)": "rewards/strict_correctness_reward/mean"}
    result = {"window_updates": HACKING_WINDOW, "smoothing_updates": SMOOTHING, "runs": {}}
    cols = 2 if len(args.runs) > 1 else 1
    rows = -(-len(args.runs) // cols)
    width, height = max(6 * cols, 9), 4 * rows  
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), sharex=True,
                             sharey=True, squeeze=False)
    for ax in axes.flat[len(args.runs):]:
        ax.set_visible(False)
    ymax = 1.0
    for ax, run in zip(axes.flat, args.runs):
        log = [x for x in json.loads((REPO / "results" / "runs" / run / "train_log.json")
                                     .read_text())["log_history"] if "loss" in x]
        series = {name: [x[key] for x in log] for name, key in curves.items()}
        format_updates = sum(v > 0 for v in series["format"])
        corr = (statistics.correlation(series["format"], series["correctness"])
                if format_updates >= MIN_FORMAT_UPDATES else None)
        result["runs"][run] = {
            "updates": len(log), "updates_with_any_format_reward": format_updates,
            "corr_format_correctness": corr,
            "detector": detect_hacking(series["total reward"], series["correctness"])}
        x = range(1, len(log) + 1)
        for name, values in series.items():
            if name == "total reward":  # dashed and on top: it coincides with correctness here
                ax.plot(x, moving_average(values, SMOOTHING), label=name, linewidth=1.5,
                        color="black", linestyle="--", zorder=3)
                continue
            line, = ax.plot(x, moving_average(values, SMOOTHING), label=name, linewidth=1.5)
            ax.plot(x, values, color=line.get_color(), alpha=0.15, linewidth=0.5)
        ax.set_title(run)
        ymax = max(ymax, max(series["total reward"]))
        ax.grid(alpha=0.3)
    axes.flat[0].set_ylim(0, ymax)  # the axes are shared, so this sets all panels
    for ax in axes[-1]:
        ax.set_xlabel("update")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean reward per update")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Reward components during training (trailing {SMOOTHING}-update mean; "
                 "raw values faint)", y=0.995)
    fig.tight_layout(rect=(0, 0.45 / height, 1, 1 - 0.4 / height))
    figure = REPO / args.figure
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    for run, r in result["runs"].items():
        d = r["detector"]
        print(f"{run} | updates with any format reward: {r['updates_with_any_format_reward']} of "
              f"{r['updates']} | corr(format, correctness): {r['corr_format_correctness']} | "
              f"total gain {d['total_gain']:+.3f} {[round(v, 3) for v in d['total_gain_ci95']]} | "
              f"correctness gain {d['correctness_gain']:+.3f} | flagged: {d['flagged']}")
    print(f"figure {figure}; data {out}")

def samples(args):
    """A small, rule-chosen sample of logged completions to commit: the first two at every
    10th generation step (and the last), plus the first two CJK completions at the step
    with the most CJK completions."""
    for run in args.runs:
        rows = [json.loads(line) for line in open(Path(args.output_root) / run / "completions.jsonl")]
        by_step = {}
        for r in rows:
            by_step.setdefault(r["step"], []).append(r)
        last = max(by_step)
        chosen = {s: by_step[s][:2] for s in sorted(by_step) if s % 10 == 0 or s == last}
        worst = max(by_step, key=lambda s: sum(bool(CJK.search(r["completion"])) for r in by_step[s]))
        cjk_rows = [r for r in by_step[worst] if CJK.search(r["completion"])][:2]
        out = REPO / "results" / "runs" / run / "completion_samples.json"
        out.write_text(json.dumps({
            "rule": "first two completions at every 10th generation step and the last; first two "
                    "CJK completions at the step with the most CJK completions",
            "every_10th_step": chosen, "most_cjk_step": worst, "most_cjk_examples": cjk_rows,
        }, indent=1) + "\n")
        print(f"{run}: {sum(len(v) for v in chosen.values())} sampled completions; most CJK at "
              f"generation step {worst}; written to {out}")


def summary(args):
    """Print every number the README quotes, in README order, from committed results only."""
    from src.reward import is_formatted

    res = REPO / "results"

    def load(path):
        return json.loads((res / path).read_text())

    def pct(v):
        return f"{100 * v:.1f}%"

    def interval(c, signed=False):
        f = "{:+.1f}" if signed else "{:.1f}"
        return "[" + f.format(100 * c[0]) + ", " + f.format(100 * c[1]) + "]"

    def metric(path, name):
        m = load(path)["metrics"][name]
        return f"{pct(m['value'])} {interval(m['ci95'])}"

    def change(path, name="lenient_correct"):
        m = load(path)["measures"][name]
        return (f"{pct(m['before'])} -> {pct(m['after'])}, {100 * m['difference']:+.1f} points "
                f"{interval(m['paired_ci95'], signed=True)}, "
                f"+{m['became_true']} / -{m['became_false']}")

    def section(title):
        print(f"\n== {title}")

    section("Environment (smoke tests)")
    for path in sorted((res / "runs").glob("*_smoke/record.json")):
        r = json.loads(path.read_text())
        c, g = r["checks"]["context"]["result"], r["checks"]["grpo_two_steps"]["result"]
        print(f"{path.parent.name}: {r['status']}; {c['gpu']}; TRITON_PTXAS_PATH set: "
              f"{c['triton_ptxas_path_set']}; {c['ptxas_version']}; base drift after 2 syncs "
              f"{g['base_max_abs_change']:.2e} in {g['base_tensors_changed']} tensors")

    section("Data")
    print(f"train prompts {load('runs/grpo_0.5b/train_log.json')['settings']['train_prompts']}, "
          f"validation {load('runs/grpo_0.5b/val/final.json')['metrics']['n']}, "
          f"test {load('baseline.json')['metrics']['n']}; "
          f"fingerprint {load('baseline.json')['settings']['data_fingerprint']}")

    section("Test accuracy (greedy; 95% bootstrap intervals) - the README results table")
    for label, path in (("0.5B, untrained", "baseline.json"),
                        ("0.5B, GRPO, seed 0", "grpo_0.5b.json"),
                        ("0.5B, GRPO, seed 1", "runs/grpo_0.5b_seed1/test.json"),
                        ("0.5B, GRPO without KL, seed 0", "ablation_no_kl.json"),
                        ("0.5B, GRPO without KL, seed 1", "runs/ablation_no_kl_seed1/test.json"),
                        ("1.5B, untrained", "baseline_1.5b.json"),
                        ("1.5B, GRPO, seed 0", "grpo_1.5b.json")):
        print(f"{label}: strict {metric(path, 'strict_accuracy')}, "
              f"lenient {metric(path, 'lenient_accuracy')}")

    section("Baselines on test (greedy)")
    for label, path, rep in (("0.5B", "baseline.json", "runs/compare_baseline_repeat.json"),
                             ("1.5B", "baseline_1.5b.json", "runs/compare_baseline_1.5b_repeat.json")):
        ex = load(path)["examples"]
        count = lambda s: sum(s in e["completion"] for e in ex)  # noqa: E731
        print(f"{label}: strict {metric(path, 'strict_accuracy')}, lenient "
              f"{metric(path, 'lenient_accuracy')}, strict parse {metric(path, 'strict_parse_rate')}, "
              f"truncation {metric(path, 'truncation_rate')}; <answer> in {count('<answer>')}, "
              f"<think> in {count('<think>')}, \\boxed in {count(chr(92) + 'boxed')} of {len(ex)}; "
              f"repeat {change(rep)}, {len(ex) - load(rep)['identical_completions']} completions differ")

    section("Format probes (200 training prompts x 16 samples, temperature 1.0)")
    for label, path in (("0.5B", "runs/format_probe_0.5b.json"), ("1.5B", "runs/format_probe_1.5b.json")):
        p = load(path)
        c, n = p["completion_counts"], p["completion_counts"]["n"]
        full = sum(is_formatted(t) for e in p["examples"] for t in e["completions"])
        print(f"{label}: " + ", ".join(f"{k} {pct(c[k] / n)}" for k in FEATURES)
              + f", full format {full} of {n}; groups of 8 varying in strict parse "
              f"{pct(p['group_signal']['8']['strict_parse_varies'])}, in correctness "
              f"{pct(p['group_signal']['8']['lenient_correct_varies'])}")

    section("vLLM vs trainer log-probs (64 training prompts)")
    check = load("runs/logprob_check_0.5b/logprob_check.json")
    for when in ("before_training", "after_training"):
        x = check[when]
        d, q = x["trainer_minus_vllm"], x["sequence_ratio_trainer_over_vllm"]
        print(f"{when}: {x['tokens']} tokens; trainer minus vLLM per token mean {d['mean']:+.5f}, "
              f"sd {d['std']:.4f}, mean abs {d['mean_abs']:.4f}, max abs {d['max_abs']:.2f}; "
              f"sequence ratio median {q['median']:.2f}, 5th to 95th percentile {q['p05']:.2f} to "
              f"{q['p95']:.2f}; movement correlation {x['corr_vllm_movement_vs_trainer_movement']}")

    section("Training runs (435 updates each)")
    for run in ("grpo_0.5b", "grpo_0.5b_seed1", "ablation_no_kl", "ablation_no_kl_seed1", "grpo_1.5b"):
        log = load(f"runs/{run}/train_log.json")
        h = [x for x in log["log_history"] if "loss" in x]
        kl = [x["kl"] for x in h if "kl" in x]
        kl_text = f"KL median {statistics.median(kl):.4f}, max {max(kl):.1f}" if kl else "no KL logged"
        print(f"{run}: {log['wall_seconds']:.0f} s, {log['wall_seconds'] / len(h):.1f} s per update, "
              f"peak GPU {log['peak_memory_allocated_gb']} GB; {kl_text}; largest pre-clip gradient "
              f"norm {max(x['grad_norm'] for x in h):.1f}; zero-gradient updates "
              f"{sum(x['grad_norm'] == 0 for x in h)}; base drift {log['base_max_abs_change']:.2e} "
              f"in {log['base_tensors_changed']} tensors")

    section("0.5B main run (beta 0.04) vs baseline, test")
    print(f"trained: strict {metric('grpo_0.5b.json', 'strict_accuracy')}, "
          f"lenient {metric('grpo_0.5b.json', 'lenient_accuracy')}")
    for name in ("lenient_correct", "strict_correct", "boxed_used", "boxed_correct", "gold_anywhere"):
        print(f"{name}: {change('runs/compare_0.5b.json', name)}")
    c = load("runs/compare_0.5b.json")
    print(f"lenient gains {c['lenient_gains']}, already containing the correct number "
          f"{c['lenient_gains_with_gold_already_present']}; unchanged completions "
          f"{c['identical_completions']}")
    print(f"repeat: {change('runs/compare_0.5b_repeat.json')}")
    print(f"seed 1: lenient {metric('runs/grpo_0.5b_seed1/test.json', 'lenient_accuracy')}; "
          f"vs baseline {change('runs/compare_seed1_main_vs_baseline.json')}")
    print(f"validation, base vs final: {change('runs/compare_0.5b_val.json')}; gold anywhere "
          f"{change('runs/compare_0.5b_val.json', 'gold_anywhere')}")
    curve = sorted((0 if p.stem == "checkpoint-0" else int(p.stem.split("-")[1]),
                    json.loads(p.read_text())["metrics"]["lenient_accuracy"]["value"])
                   for p in (res / "runs/grpo_0.5b/val").glob("checkpoint-*.json"))
    print("validation curve (update: lenient): " + ", ".join(f"{u}: {pct(v)}" for u, v in curve))

    section("KL ablation (beta 0) vs main run, test")
    for seed, (abl, vs_main, vs_base) in (
            ("0", ("ablation_no_kl.json", "runs/compare_ablation_vs_main.json",
                   "runs/compare_ablation_vs_baseline.json")),
            ("1", ("runs/ablation_no_kl_seed1/test.json", "runs/compare_seed1_ablation_vs_main.json",
                   "runs/compare_seed1_ablation_vs_baseline.json"))):
        print(f"seed {seed}: ablation lenient {metric(abl, 'lenient_accuracy')}; vs main "
              f"{change(vs_main)}; boxed vs main {change(vs_main, 'boxed_used')}; gold anywhere vs "
              f"main {change(vs_main, 'gold_anywhere')}; vs baseline {change(vs_base)}")
    print(f"ablation repeat (seed 0): {change('runs/compare_ablation_repeat.json')}")
    for run in ("grpo_0.5b", "grpo_0.5b_seed1", "ablation_no_kl", "ablation_no_kl_seed1"):
        print(f"KL(final || base) {run}: "
              f"{load(f'runs/kl_from_base_{run}.json')['kl_per_token_estimate']:.4f} per token")
    for path in ("runs/generations_0.5b.json", "runs/generations_0.5b_seed1.json"):
        for run, W in load(path)["runs"].items():
            worst = min(W, key=lambda w: w["correctness_reward"])
            print(f"{run}: worst window {worst['updates'][0]}-{worst['updates'][1]}: correctness "
                  f"{worst['correctness_reward']:.3f}, CJK {pct(worst['cjk'])}, under 20 tokens "
                  f"{pct(worst['under_20_tokens'])}, clipped {pct(worst['clipped_ratio'])}; final "
                  f"window: tokens {W[-1]['mean_tokens']:.0f}, boxed {pct(W[-1]['boxed'])}, think "
                  f"{pct(W[-1]['think_tag'])}, repeated line {pct(W[-1]['repeated_line'])}, "
                  f"distinct 4-grams {W[-1]['distinct_4gram_ratio']:.3f}")

    section("Reward-hacking detector (first vs last 50 updates)")
    for path in ("runs/hacking_0.5b.json", "runs/hacking_1.5b.json"):
        for run, r in load(path)["runs"].items():
            d = r["detector"]
            print(f"{run}: flagged {d['flagged']}; total gain {d['total_gain']:+.3f} "
                  f"{[round(v, 3) for v in d['total_gain_ci95']]}; correctness gain "
                  f"{d['correctness_gain']:+.3f} {[round(v, 3) for v in d['correctness_gain_ci95']]}; "
                  f"updates with any format reward {r['updates_with_any_format_reward']}; "
                  f"corr(format, correctness) {r['corr_format_correctness']}")

    section("1.5B: trained vs baseline, and across scales, test")
    print(f"trained: strict {metric('grpo_1.5b.json', 'strict_accuracy')}, lenient "
          f"{metric('grpo_1.5b.json', 'lenient_accuracy')}, strict parse "
          f"{metric('grpo_1.5b.json', 'strict_parse_rate')}")
    for name in ("lenient_correct", "strict_correct", "gold_anywhere"):
        print(f"{name}: {change('runs/compare_1.5b.json', name)}")
    c = load("runs/compare_1.5b.json")
    print(f"lenient gains {c['lenient_gains']}, already containing the correct number "
          f"{c['lenient_gains_with_gold_already_present']}")
    print(f"repeat: {change('runs/compare_1.5b_repeat.json')}")
    print(f"baselines, 0.5B -> 1.5B: {change('runs/compare_baselines_0.5b_vs_1.5b.json')}")
    print(f"trained, 0.5B -> 1.5B: {change('runs/compare_trained_0.5b_vs_1.5b.json')}")
    W = load("runs/generations_1.5b.json")["runs"]["grpo_1.5b"]
    print(f"final window: tokens {W[-1]['mean_tokens']:.0f}, repeated line "
          f"{pct(W[-1]['repeated_line'])}, CJK {pct(W[-1]['cjk'])}, answer tag "
          f"{pct(W[-1]['answer_tag'])}, think {pct(W[-1]['think_tag'])}")
    print(f"KL(final || base): "
          f"{load('runs/kl_from_base_grpo_1.5b.json')['kl_per_token_estimate']:.4f} per token")


def main():
    parser = argparse.ArgumentParser(description="Measurements that inform or explain results.")
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("format-probe", help="format and signal rates under sampling")
    probe.add_argument("--config", nargs="+", default=["config/base.yaml"])
    probe.add_argument("--out", required=True, help="output JSON path, relative to the repository")
    cmp_ = commands.add_parser("compare", help="paired comparison of two evaluations")
    cmp_.add_argument("--before", required=True, help="evaluation JSON, relative to the repository")
    cmp_.add_argument("--after", required=True, help="evaluation JSON, relative to the repository")
    cmp_.add_argument("--out", required=True, help="output JSON path, relative to the repository")
    gen = commands.add_parser("generations", help="degeneracy measures per window of updates")
    gen.add_argument("--runs", nargs="+", required=True)
    gen.add_argument("--output-root", required=True)
    gen.add_argument("--out", required=True)
    kl = commands.add_parser("kl-from-base", help="KL(final || base) from a run's last completions")
    kl.add_argument("--config", nargs="+", default=["config/base.yaml"])
    kl.add_argument("--run", required=True)
    kl.add_argument("--output-root", required=True)
    kl.add_argument("--out", required=True)
    ex = commands.add_parser("examples", help="the same seeded test problems across evaluations")
    ex.add_argument("--evals", nargs="+", required=True)
    ex.add_argument("--k", type=int, default=3)
    ex.add_argument("--seed", type=int, default=0)
    ex.add_argument("--out", required=True)
    hk = commands.add_parser("hacking", help="reward components over training, detector, figure")
    hk.add_argument("--runs", nargs="+", required=True)
    hk.add_argument("--out", required=True)
    hk.add_argument("--figure", required=True)
    smp = commands.add_parser("samples", help="a small rule-chosen sample of logged completions")
    smp.add_argument("--runs", nargs="+", required=True)
    smp.add_argument("--output-root", required=True)
    commands.add_parser("summary", help="every number the README quotes, from committed results")
    args = parser.parse_args()
    {"format-probe": format_probe, "compare": compare, "generations": generations,
     "kl-from-base": kl_from_base, "examples": examples, "hacking": hacking,
     "samples": samples, "summary": summary}[args.command](args)

if __name__ == "__main__":
    main()