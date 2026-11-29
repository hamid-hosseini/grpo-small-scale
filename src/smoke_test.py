"""Step 2 smoke test: show that the pinned stack runs end to end on this machine.

Run from the repository root:  python -m src.smoke_test

Checks run in this order and stop at the first failure:
  1. context: host, driver, gcc, git commit, environment variables, ptxas, model snapshot
  2. environment pins (src.env_check)
  3. bf16 matmul on the GPU
  4. an explicit Triton kernel
  5. a torch.compile function (Inductor generates Triton kernels)
  6. vLLM chat generation, in a child process so its GPU memory is fully released
  7. two GRPO steps with TRL, PEFT LoRA and vLLM in colocate mode

Writes results/runs/<UTC timestamp>_smoke/: record.json (rewritten after every
check, so a crash still leaves a record of what passed), freeze.txt (pip freeze)
and vllm_child.log. Every training setting below is smoke-only and is not reused
in config/. Settings not listed are TRL 0.18.2 defaults; the full resolved
GRPOConfig is saved in record.json.
"""

import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# TRL 0.18.2 copies weights into vLLM through llm_engine.model_executor, which
# vLLM 0.8.5's V1 engine creates only when its engine core runs in this process.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from src.env_check import check_environment  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPTS = [
    "What is 17 + 25?",
    "What is 9 times 8?",
    "What is 100 minus 37?",
    "What is 144 divided by 12?",
]
ENV_VARS = [
    "LD_LIBRARY_PATH", "HF_HOME", "CUDA_VISIBLE_DEVICES", "TRITON_PTXAS_PATH",
    "VLLM_USE_V1", "VLLM_ENABLE_V1_MULTIPROCESSING", "HF_HUB_OFFLINE", "VLLM_CACHE_ROOT",
]


def run(args):
    """Return a command's stdout, or a description of why it could not run."""
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as err:
        return f"unavailable: {err}"


def context():
    from huggingface_hub import snapshot_download

    bundled = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas"
    ptxas = os.environ.get("TRITON_PTXAS_PATH") or str(bundled)
    ptxas_out = run([ptxas, "--version"])
    return {
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": run(["git", "-C", str(REPO), "rev-parse", "HEAD"]),
        "git_status": run(["git", "-C", str(REPO), "status", "--porcelain"]),
        "gpu": run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader"]),
        "gcc": run(["gcc", "--version"]).splitlines()[0],
        "env": {name: os.environ.get(name) for name in ENV_VARS},
        "triton_ptxas_path_set": "TRITON_PTXAS_PATH" in os.environ,
        "ptxas_used": ptxas,
        "ptxas_version": next((line for line in ptxas_out.splitlines() if "release" in line),
                              ptxas_out),
        "model": MODEL,
        "model_snapshot": Path(snapshot_download(MODEL, local_files_only=True)).name,
    }


def check_matmul():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch sees no GPU")
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    ref = a.float() @ b.float()
    rel = ((a @ b).float() - ref).norm().item() / ref.norm().item()
    if rel > 1e-2:
        raise RuntimeError(f"bf16 matmul relative error {rel} exceeds 1e-2")
    return {
        "device": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "rel_error_vs_fp32": rel,
    }


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def check_triton():
    import torch

    n = 1_000_003  # not a multiple of the block size, so the masked tail runs too
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    _add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    torch.cuda.synchronize()
    if not torch.equal(out, x + y):
        raise RuntimeError("Triton kernel output differs from torch")
    return {"elements": n, "matches_torch_exactly": True}


def check_compile():
    import torch

    def f(x):
        return torch.nn.functional.gelu(x) * 2.0 + 1.0

    x = torch.randn(1 << 20, device="cuda")
    err = (torch.compile(f)(x) - f(x)).abs().max().item()
    if err > 1e-5:
        raise RuntimeError(f"compiled output differs from eager by {err}")
    return {"max_abs_err_vs_eager": err}


def vllm_generate():
    """Runs in the child process: greedy chat generation for the four prompts."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=MODEL, gpu_memory_utilization=0.3, max_model_len=192, seed=0)
    params = SamplingParams(temperature=0.0, max_tokens=32)
    outputs = llm.chat([[{"role": "user", "content": p}] for p in PROMPTS], params)
    texts = [o.outputs[0].text for o in outputs]
    if not all(t.strip() for t in texts):
        raise RuntimeError(f"empty completion in {texts!r}")
    return {"texts": texts}


def check_vllm_generate(out):
    result_file = out / "vllm_child.json"
    with open(out / "vllm_child.log", "w") as log:
        proc = subprocess.run(
            [sys.executable, "-m", "src.smoke_test", "--vllm-child", str(result_file)],
            cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"vLLM child exited with code {proc.returncode}; "
                           f"see {out / 'vllm_child.log'}")
    result = json.loads(result_file.read_text())
    result_file.unlink()
    return result


def length_reward(completions, **kwargs):
    """Smoke-only reward: meaningless, but almost surely differs within a group,
    so advantages are non-zero and a gradient flows."""
    return [len(c[0]["content"]) / 100.0 for c in completions]


def check_grpo():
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
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    dataset = Dataset.from_list([{"prompt": [{"role": "user", "content": p}]} for p in PROMPTS])
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    with tempfile.TemporaryDirectory() as tmp:  # nothing is saved; it should stay empty
        args = GRPOConfig(
            output_dir=tmp,
            num_generations=4,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=1,
            max_steps=2,
            max_prompt_length=128,
            max_completion_length=64,
            learning_rate=1e-5,
            beta=0.04,
            temperature=1.0,
            top_p=1.0,
            top_k=None,
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=0.3,
            bf16=True,
            seed=0,
            logging_steps=1,
            report_to="none",
            save_strategy="no",
        )
        trainer = GRPOTrainer(model=MODEL, reward_funcs=length_reward, args=args,
                              train_dataset=dataset, peft_config=lora)
        params = dict(trainer.model.named_parameters())
        lora_before = {n: p.detach().float().cpu().clone() for n, p in params.items() if "lora_" in n}
        base_before = {n: p.detach().cpu().clone() for n, p in params.items() if "lora_" not in n}
        torch.cuda.reset_peak_memory_stats()
        trainer.train()
        leftovers = sorted(os.listdir(tmp))

    steps = trainer.state.global_step
    if steps != 2:
        raise RuntimeError(f"expected 2 steps, trainer reached {steps}")
    lora_change = max((params[n].detach().float().cpu() - b).abs().max().item()
                      for n, b in lora_before.items())
    if lora_change == 0:
        raise RuntimeError("LoRA weights did not change; no update reached the adapter")
    if not trainer.state.log_history:
        raise RuntimeError("trainer produced no log history")
    # Measured, not asserted: TRL merges LoRA into the base weights before each
    # vLLM sync and unmerges after, and float rounding may not restore every bit.
    base_changed = {}
    for n, b in base_before.items():
        d = (params[n].detach().cpu().float() - b.float()).abs().max().item()
        if d > 0:
            base_changed[n] = d
    return {
        "criterion_1_steps_completed": steps,
        "criterion_2_lora_max_abs_change": lora_change,
        "criterion_3_base_unchanged": not base_changed,
        "base_tensors_changed": len(base_changed),
        "base_max_abs_change": max(base_changed.values(), default=0.0),
        "criterion_4_log_history": trainer.state.log_history,
        "peak_memory_allocated_during_train_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_memory_reserved_during_train_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "trainer_output_dir_files": leftovers,
        "grpo_config": args.to_dict(),
    }


def main():
    if "--vllm-child" in sys.argv:
        result_file = Path(sys.argv[sys.argv.index("--vllm-child") + 1])
        result_file.write_text(json.dumps(vllm_generate()))
        return
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME is not set. Point it at the model cache so nothing "
                 "downloads into the default cache in your home directory.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = REPO / "results" / "runs" / f"{stamp}_smoke"
    out.mkdir(parents=True)
    (out / "freeze.txt").write_text(run([sys.executable, "-m", "pip", "freeze"]) + "\n")
    record = {"started_utc": stamp, "status": "running", "checks": {}}

    def save():
        (out / "record.json").write_text(json.dumps(record, indent=2, default=str))

    checks = [
        ("context", context),
        ("environment", check_environment),
        ("gpu_matmul", check_matmul),
        ("triton_kernel", check_triton),
        ("torch_compile", check_compile),
        ("vllm_generate", lambda: check_vllm_generate(out)),
        ("grpo_two_steps", check_grpo),
    ]
    for name, fn in checks:
        start = time.perf_counter()
        try:
            result = fn()
        except Exception:
            record["checks"][name] = {"ok": False,
                                      "seconds": round(time.perf_counter() - start, 1),
                                      "error": traceback.format_exc()}
            record["status"] = f"failed at {name}"
            save()
            sys.exit(f"FAILED at {name}; see {out / 'record.json'}")
        record["checks"][name] = {"ok": True,
                                  "seconds": round(time.perf_counter() - start, 1),
                                  "result": result}
        save()
        print(f"ok  {name}  ({record['checks'][name]['seconds']} s)", flush=True)
    record["status"] = "passed"
    save()
    print(f"PASSED; record in {out}")


if __name__ == "__main__":
    main()