# Log

Dated running log, oldest first. It records failed and wasted runs as well as
successful ones, with how long each took. GPU budget: 20 GPU-hours in total,
counted as allocated time (wall time x number of GPUs), failures included.

## 2026-11-28

- **Pins approved (step 1).** trl 0.18.2, vllm 0.8.5.post1, torch 2.6.0, peft 0.15.2,
  transformers 4.51.3, accelerate 1.6.0, datasets 3.6.0. TRL's colocate mode first
  appears in 0.18.0, and later TRL versions require newer vLLM. vLLM 0.8.5.post1 is
  built against torch 2.6.0 with CUDA 12.4, one minor version above what driver
  545.23.08 supports (12.3), so the stack relies on CUDA minor version compatibility,
  which excludes PTX JIT. Fallback if it failed: the CUDA 11.8 builds.
- **Install attempt 1 failed: disk quota.** Slurm job 12225563 (imanilab, 1 GPU,
  21:10:46 to 22:12:42, 1:01:56, 1.03 GPU-h). The venv was created in
  ~/Thesis/GRPO/.venv, and `pip install vllm==0.8.5.post1` failed during installation
  with OSError Errno 122, Disk quota exceeded. The 102T free on /home belongs to the
  filesystem; the per-user home quota is about 0.07 TiB, fixed, and was already full
  (~/.local alone held 46G). No GPU computation ran in this session.
- **Unneeded 2-GPU session.** Job 12226493 (imanilab, 2 GPUs, 22:48:36 to 22:51:35,
  0:02:59, 0.10 GPU-h), cancelled without use. Because the budget counts allocated
  time, installing and editing now happen in CPU-only jobs, and GPU work runs as
  single `srun` commands that release the GPU when they finish.
- **Storage moved to /projects.** Research Computing documents that environments
  belong in the PI's /projects directory. The venv and the Hugging Face cache now live
  in /projects/ImaniLab/hosseini.ha/grpo-small-scale/. ImaniLab was at 1.17 TiB, above
  its 1.00 TiB soft limit (1.50 TiB hard), so the footprint is kept small and pip runs
  with --no-cache-dir.

## 2026-11-28 to 29, CPU job 12226604 (short partition, d0005, no GPU cost)

- **Broken venv deleted** from home: 6 min 25 s for about 20,700 files, a measure of
  how slow file operations are on this storage.
- **Install attempt 2 succeeded:** one `pip install` of all seven pins, 32 min 38 s.
  `pip check` found no broken requirements. Unpinned dependencies resolved to late-2026
  versions far newer than the pinned stack (openai 3.60.0, pandas 3.1.1, pyarrow
  26.0.1, setuptools 84.2.1, numpy 2.2.6). Unexpected packages traced to their source:
  openai -> httpx2 -> httpcore2; fastapi-cloud-cli -> agent-detector,
  detect-installer, fastar, rignore; vllm -> ray[cgraph] -> cupy-cuda12x.
- **Jupyter kernel.** ipykernel 7.4.0 installed with the pre-install freeze as a
  constraints file, so no existing package could change (3 min 52 s). The kernel
  "Python (grpo-small-scale)" sets HF_HOME to the project cache and clears
  LD_LIBRARY_PATH. Neither the plain shell nor JupyterLab loads a CUDA module;
  JupyterLab loads anaconda3/2024.06 and nodejs and puts their library folders on
  LD_LIBRARY_PATH.
- **Repository created** (.gitignore first, then requirements.txt). Multi-line pastes
  into this terminal gain a blank line before each line, so files are written in the
  JupyterLab editor or with one-line commands.
- **Qwen2.5-0.5B-Instruct downloaded** into the project cache in 8.0 s, snapshot
  7ae557604adf67be50417f59c2c2f167def9a775.

## 2026-11-29

- **Code reading before the smoke test** (TRL 0.18.2, vLLM 0.8.5.post1):
  - vLLM's context length is max_prompt_length + max_completion_length.
  - vLLM's sampling seed is fixed at process_index // tensor_parallel_size, which is
    0 on one GPU; GRPOConfig.seed never reaches vLLM.
  - TRL sets no distributed environment variables for vLLM's external_launcher;
    the smoke test sets RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT
    where unset.
  - TRL's weight sync reaches vLLM's model through a V0-style path. vLLM's V1 engine
    creates that path only when its engine core runs in-process, so the smoke test
    sets VLLM_ENABLE_V1_MULTIPROCESSING=0.
  - TRL merges LoRA into the base weights before each sync and unmerges after.
- **Correction to step 1:** the blog comment cited as evidence that TRL colocate works
  with vLLM 0.8.5 was a report of an error, not of a working setup.
- **Smoke test dry run** on a CPU node (JupyterLab job 12227214, no GPU), 22 s. It
  stopped at gpu_matmul as intended. Its record was deleted, because it ran
  uncommitted code on a node without a GPU.
- **Smoke test PASSED.** Job 12227488 (imanilab, 1 GPU, 00:33:56 to 00:40:00, 0:06:04,
  0.10 GPU-h), `make smoke` at commit a8420e0, record in
  results/runs/20261129T053400Z_smoke/. Check durations: context 1.0 s, environment
  4.8 s, gpu_matmul 1.7 s, triton_kernel 5.7 s, torch_compile 49.3 s, vllm_generate
  197.7 s, grpo_two_steps 91.5 s.
  - TRITON_PTXAS_PATH was not needed. Triton's bundled ptxas (CUDA 12.4, V12.4.99)
    compiled kernels that driver 545.23.08 loaded.
  - The largest LoRA weight change was 1.5006e-05, the step 1 plus step 2 learning
    rates (1e-5 + 5e-6), as expected from Adam's first steps.
  - The base weights are not exactly frozen: 168 tensors (24 layers x 7 LoRA-wrapped
    projections) changed by at most 2.98e-08 (2^-25, about one fp32 rounding step)
    from merge-then-unmerge rounding. The base was fp32, TRL's default. In bf16 one
    rounding step at this size is about 2^16 times larger and would recur at every
    sync, so it must be measured before the base is loaded in bf16.
  - KL was 0.0 at step 1 and 0.000455 at step 2; frac_reward_zero_std was 0.0.
  - The loss was negative (-0.79, -0.86): loss_type bnpo averages over tokens, and the
    smoke reward grows with length, so longer completions carry both more tokens and
    the positive advantages.
  - Defaults to set explicitly in config/grpo.yaml: learning_rate 1e-6, beta 0.04,
    loss_type bnpo, scale_rewards True, and a learning rate that decays linearly to
    zero over max_steps.
  - With WORLD_SIZE=1 set, Accelerate wrapped the model in DDP on one GPU
    (find_unused_parameters=True warning), adding overhead to every step.
  - vLLM wrote its compile cache to ~/.cache/vllm in the home directory. The first
    vLLM start compiled from scratch (198 s in total); the second reused the cache.
  - FlashInfer is not installed, so vLLM uses its PyTorch top-p/top-k sampler.
  - Peak memory during training was 24.7 GB, almost all of it vLLM's KV cache.
  - Not shown by this test: that vLLM received the updated weights. The log-prob
    comparison between vLLM and the trainer will test this.
- **Budget:** 1.23 of 20 GPU-h used (1.13 in sessions with no GPU computation, 0.10
  on the smoke test); 18.77 remaining.


  
## 2026-11-29 (continued)

- **Compute.** The 20 GPU-hour budget no longer applies: the advisor provides the GPUs
  at no cost and sessions are requested as needed. JupyterLab job 12237408 (imanilab,
  1 A100, 8 cores, 32 GB, 24 h) on d3233; a labmate uses the node's other GPU. The first
  smoke test's measured peak memory was 5,298,500 KB (about 5.1 GB).
- **Format decision:** format A, `<think> ... </think> <answer> ... </answer>`, with strict
  and lenient accuracy both reported.
- **GSM8K** downloaded at revision 740312add88f781978c0658806c59bc2815b9866: 7,473 train,
  1,319 test. Every final answer is an integer; 93 use thousands commas (79 train, 14 test);
  every solution has exactly one `####`; no train question appears in the test split.
- **Split** (approved): train 6,973, validation 500 (seed 0, chosen by SHA-256 of the
  question), test 1,319, no checkpoint selection. Data fingerprint
  d4e9e50eabab8e4c4706ee823cfe4909bd741f146f9d07d7cf80ad37f45565fa. The validation set is
  spread evenly over the train split (chi-square 10.8 on 9 df, p about 0.29; mean row index
  3,605 against 3,736 expected, about 1.4 standard errors).
- **Offline loading:** `datasets` reports using "the latest cached version" in offline mode,
  which could load a different version if one were cached. Every result now records the
  data fingerprint, and a unit test asserts it.
- **base.yaml:** the DeepSeek-R1 (R1-Zero) template as the system prompt, verbatim; model
  revision pinned. Makefile and kernel run with HF_HUB_OFFLINE=1 and vLLM's cache in the
  project folder. pyyaml 6.0.4 and pytest 9.2.0 pinned as direct dependencies.
- **Smoke test rerun** in the new environment (offline, project vLLM cache): PASSED in
  3 min 30 s at commit d6e1f80, record results/runs/20261129T204717Z_smoke/. The base-weight
  drift reproduced exactly (168 tensors, at most 2.98e-08). The largest LoRA change differed
  from the first run's in the 12th digit, so runs are not bit-identical.
- **Extraction and evaluation** written and tested before any training: 30 tests pass, and
  6 known limitations of the extractor are kept as expected failures.
- **Correction:** `make test | tail` returns tail's exit status, so a failing test would not
  have stopped the commit that followed. Such commands now start with `set -o pipefail`.
- **Baseline (step 4):** `make baseline`, 1 min 42 s in total (estimated 3 to 6 min); vLLM
  start-up 60 s, generation 14.0 s. Strict accuracy 0.0000 [0.0000, 0.0000]; lenient
  accuracy 0.4579 [0.4306, 0.4852]; strict-parse rate 0.0015; truncation rate 0.0121.
  The zero is real, not a parser artifact: `<answer>` appears in 3 of 1,319 completions
  (a loose pattern for any case or spacing also finds 3), `<think>` in 1, while `\boxed`
  appears in 620. Under greedy decoding the model ignores the requested tags and keeps its
  own `\boxed` habit.
- **Baseline repeat:** `make baseline-repeat`, 1 min 34 s. Lenient accuracy 0.4549
  [0.4276, 0.4822]. 146 of 1,319 completions differ from the first run, and 8 problems
  changed between correct and wrong (604 correct, then 600). Paired 95% interval of the
  difference: [-0.0076, +0.0008]. Greedy vLLM evaluation is not reproducible bit for bit
  here; run-to-run variation moved lenient accuracy by about 0.3 points.
- **Open for step 5:** whether format A can be learned from a starting point where the
  tags almost never appear. To be measured under sampling before training is designed.

  
## 2026-11-29 (step 5)

- **Format probe:** `make format-probe`, 1 min 35 s; 200 training prompts x 16 samples at
  temperature 1.0. Answer tag 4.3%, strict parse 2.6%, think block 1.8%, `\boxed` 18.6%,
  lenient correct 39.0%, truncated 0.16%. Share of prompts whose group varies, for groups
  of 4 / 8 / 16: strict parse 9.5% / 16.0% / 34.5%; lenient correctness 59.5% / 79.5% /
  86.5%. Format A kept.
- **Rewards (approved):** correctness uses lenient extraction; format is binary (one
  non-empty think block, then one strictly parseable answer block, whitespace only around
  them); weights 1.0 / 1.0; strict correctness logged with weight 0.
- **Training settings (approved):** 8 completions per prompt, 16 prompts per update, one
  pass over the training pool, learning rate 1e-5 constant, LoRA r=16 / alpha=32 on all
  seven projections, beta 0.04, bnpo loss, fp32 base with bf16 autocast. The LoRA
  learning rate and rank follow "LoRA Without Regret" (Schulman et al., 2025), whose
  summary also reports that LoRA can tolerate large batches worse than full fine-tuning;
  128 completions per update is recorded as a limitation.
- **Trial:** `make trial`, 10 updates in 143.4 s (14.1 s per update); peak GPU memory
  52.1 GB; longest training prompt 309 tokens. Base-weight drift after 10 syncs: 168
  tensors, at most 8.94e-08 (2.98e-08 after 2 syncs). Only 3 of 1,280 completions had the
  full format.
- **Format near-misses:** of 4,480 completions (trial and probe), 241 contain any tag;
  215 of those fail because they lack exactly one of each tag; only 26 have exactly one
  of each, and 7 pass. The full format's rate under sampling is about 0.16%.
- **Correction:** the step-99 reason for "no partial credit" treated the separately
  measured strict-parse and think-block rates as the rate of the full format. Decision
  after the evidence above, made before the main run: keep the binary format reward.
- **vLLM 0.8.5 log-probs** come from the raw logits, before temperature scaling. At
  temperature 1.0 with no top-p or top-k they equal the sampling distribution; at other
  temperatures they would not.
- **Log-prob and weight-sync check:** `make logprob-check`, 3 min 56 s, 64 training
  prompts. Before training (17,306 tokens): trainer minus vLLM per token mean -0.00046
  (a per-token KL of about 4.6e-4), standard deviation 0.032, mean absolute 0.0126,
  maximum 0.45. Sequence-level probability ratio, trainer over vLLM: median 0.88, 5th to
  95th percentile 0.38 to 2.21. After 10 updates: vLLM's and the trainer's movement from
  the base correlate at 0.81 (about 0.86 expected if vLLM tracked the trainer exactly up
  to the measured noise); vLLM moved 0.0191 from the base against the trainer's 0.0197;
  the trainer-vLLM gap stayed at 0.0119. The weight sync works. The uncorrected sequence
  ratios are a measured property of TRL 0.18.2 and go in the README body.
- **Main run launched:** `make train-0.5b`, 435 updates. At update 349, after 1 h 16 min:
  13.8 s per update, GPU 72% busy, 60 GB in use, checkpoints every 50 updates. Exact
  times are in its train_log.json.
- **Correction:** the launch command ended in `| tail -n 5`, which holds back all output
  until the run ends, so no progress bar appeared on screen as I had said it would.
  Progress was read from the console log written by `tee` instead.

  
## 2026-11-29 (step 5)

- **Format probe:** `make format-probe`, 1 min 35 s; 200 training prompts x 16 samples at
  temperature 1.0. Answer tag 4.3%, strict parse 2.6%, think block 1.8%, `\boxed` 18.6%,
  lenient correct 39.0%. Share of prompts whose group varies (groups of 4 / 8 / 16):
  strict parse 9.5% / 16.0% / 34.5%; lenient correctness 59.5% / 79.5% / 86.5%.
- **Rewards (approved):** correctness uses lenient extraction; format is binary (one
  non-empty think block, then one strictly parseable answer block, whitespace only around
  them); weights 1.0 / 1.0; strict correctness logged with weight 0.
- **Training settings (approved):** 8 completions per prompt, 16 prompts per update, one
  pass over the training pool, learning rate 1e-5 constant, LoRA r=16 / alpha=32 on all
  seven projections, beta 0.04, bnpo loss, fp32 base with bf16 autocast. LoRA rate and
  rank follow "LoRA Without Regret" (Schulman et al., 2025); its summary also reports that
  LoRA can tolerate large batches worse than full fine-tuning, so 128 completions per
  update is recorded as a limitation.
- **Trial:** `make trial`, 10 updates in 143.4 s; peak GPU memory 52.1 GB; longest
  training prompt 309 tokens. Only 3 of 1,280 completions had the full format.
- **Format near-misses:** of 4,480 completions (trial and probe), 241 contain any tag;
  215 of those lack exactly one of each tag; 26 have exactly one of each, and 7 pass.
  The full format's rate under sampling is about 0.16%.
- **Correction:** the step-99 reason for "no partial credit" treated separately measured
  rates as the full format's rate. Decision after the evidence, before the main run: keep
  the binary format reward.
- **vLLM 0.8.5 log-probs** come from the raw logits, before temperature scaling; at
  temperature 1.0 with no top-p or top-k they equal the sampling distribution.
- **Log-prob and weight-sync check:** `make logprob-check`, 3 min 56 s, 64 prompts. Before
  training: trainer minus vLLM per token mean -0.00046 (per-token KL about 4.6e-4),
  standard deviation 0.032, mean absolute 0.0126, maximum 0.45; sequence probability ratio
  trainer/vLLM median 0.88, 5th to 95th percentile 0.38 to 2.21. After 10 updates: vLLM's
  and the trainer's movement from the base correlate at 0.81 (about 0.86 expected for exact
  tracking plus the measured noise). The weight sync works.
- **Main run:** `make train-0.5b`, 435 updates in 5,760.8 s of training (97 min 50 s in
  total), 13.2 s per update, peak GPU memory 53.0 GB. Correction: the launch command ended
  in `| tail -n 5`, which held back all output, so progress was read from the console log.
- **Training curves** (windows of 50 updates, 6,400 completions each): correctness reward
  0.433 in the first window, 0.50 to 0.55 from update 50 on. Format reward 0.0002 in the
  first two windows and exactly 0 from update 100: the format was not learned. Think tags
  fell from 1.03% of completions to about 0.2%; answer tags stayed at 1 to 2%.
- **KL spikes:** median KL 0.0094, but update 189 had KL 1,223 (gradient norm 21,449
  before clipping at 1.0; loss 48.9, nearly all KL penalty) and update 344 had KL 4.8
  (gradient norm 70.5). Hypothesis that sampled Chinese tokens caused them: ruled out for
  update 189 (no CJK text in its 128 completions), weakly suggestive for 344. Cause open.
- **Base-weight drift** after 435 syncs: at most 5.66e-07 in 168 tensors, close to the
  random-walk prediction from 10 syncs (8.94e-08 x sqrt(43.5), about 5.9e-07).
- **Test evaluation** (`make eval-0.5b`, `make eval-0.5b-repeat`, `make compare-0.5b`):
  lenient accuracy 0.4579 -> 0.5102, difference +0.0523, paired 95% CI [+0.0273, +0.0773],
  175 problems wrong->right and 106 right->wrong. Strict accuracy 0.0000 -> 0.0008. Repeat
  of the trained model: 0.5072; every measure moved by at most 0.3 points, all intervals
  including zero.
- **Where the gain comes from (measured):** `\boxed` used 47.0% -> 82.9% (+35.9 [+32.9,
  +38.7]); boxed answer correct 22.7% -> 45.0%; correct number anywhere 57.3% -> 59.9%
  (+2.6 [+0.2, +5.0]); of the 175 gains, 54 baseline completions already contained the
  correct number. Only 16 of 1,319 completions are unchanged.
- **Where the gain comes from (believed, not measured):** roughly half of the net lenient
  gain is answer placement that last-number extraction rewards, roughly half is the right
  number newly appearing. The model converged on its own `\boxed` habit, which nothing
  rewards directly, because a final boxed answer makes the last number the answer.

  - **Validation curve:** `make val-curve-0.5b`, 23 min 22 s, 11 evaluations. Lenient
  accuracy on the 500 validation problems at updates 0 / 50 / 100 / 150 / 200 / 250 /
  300 / 350 / 400 / 435: 0.526 / 0.544 / 0.560 / 0.562 / 0.560 / 0.578 / 0.586 / 0.622 /
  0.610 / 0.618, each with a 95% interval of about +/-0.044. The final adapter equals
  checkpoint-435 (0.618). Validation accuracy kept rising until about update 350, while
  the sampled training reward levelled off by about update 200. No checkpoint is selected.


## 2026-11-29 (step 6: KL ablation)

- **Measures fixed first:** the degeneracy measures were committed in 949b249, before any
  analysis of the ablation's completions.
- **Run:** `make train-ablation`, beta 0.0, every other setting identical (asserted key by
  key). 435 updates in 4,516 s (10.4 s per update; faster than the main run's 13.2 s,
  because no reference model runs); 76 min 20 s in total.
- **Test:** lenient accuracy 0.5390 [0.5125, 0.5656]; strict accuracy 0; strict-parse
  rate 0; truncation 0.0045. Repeat: identical accuracy, 13 flips each way, 1,039 of 1,319
  completions identical.
- **Paired comparisons:** against the baseline +0.0811 [+0.0538, +0.1084]; against the
  main run +0.0288 [+0.0038, +0.0546]. Against the main run, `\boxed` usage +16.5 points
  [+14.5, +18.6], but "correct number anywhere" only +1.3 [-1.1, +3.7], not
  distinguishable from zero: the edge over the main run is consistent with answer
  placement, not with more correct numbers.
- **KL(final || base) per token**, estimated from each run's last 256 completions: main
  run 0.0089 (TRL's logged median was 0.0094), ablation 0.113, about 13 times further.
- **No lasting degeneracy:** in the final window, mean length 260 tokens, truncation
  0.16%, repeated lines 0.22 (main run 0.31), distinct 4-grams 0.90 (main run 0.92).
  The answer form collapsed onto `\boxed` (99.5%); `<think>` disappeared (0%).
- **A transient collapse, generation steps 251 to 272:** correctness fell from 0.758 at
  step 249 to exactly 0 at steps 254 to 258; `\boxed` disappeared; CJK text appeared in up
  to 81 of 128 completions; the text became incoherent (the first two CJK completions at
  step 260, the worst step, are quoted in the README). 8 updates in the episode had a
  gradient of exactly zero: every completion earned reward 0, so every advantage was 0.
  Recovered by step 273 (correctness 0.578) as rare correct completions reappeared. The
  main run had no such episode.
- **Believed, not measured:** with beta 0, nothing in the objective pulls the policy back
  once all advantages vanish, while with beta 0.04 the KL gradient toward the reference
  remains. Adam's momentum may have kept moving the policy during the zero-gradient
  updates; not verified.
- **Limitation:** one training run per setting. Paired intervals cover the choice of test
  problems, not training randomness, so the +2.9-point difference from the main run cannot
  be attributed to beta without training-seed replicates.

## 2026-11-30 (step 6: training-seed replicates)

- **Reading rule fixed first** (commit be0eb69): the beta effect is reported per seed pair;
  the direction counts as consistent only if both differences share a sign; no pooled test.
- **Runs:** `make train-0.5b-seed1`, 435 updates in 5,684.5 s; `make train-ablation-seed1`,
  435 updates in 4,852.3 s. Each differs from its seed-0 run only in the seed (asserted).
- **Test, lenient accuracy:** main seed 1 0.5095 [0.4829, 0.5360] (seed 0: 0.5102);
  ablation seed 1 0.5163 [0.4898, 0.5428] (seed 0: 0.5390). Against the baseline: main
  seed 1 +0.0516 [+0.0265, +0.0766]; ablation seed 1 +0.0584 [+0.0311, +0.0857].
- **Beta effect per seed pair** (ablation minus main): seed 0 +0.0288 [+0.0038, +0.0546];
  seed 1 +0.0068 [-0.0182, +0.0311]. Same sign, so consistent in direction by the rule,
  but only the seed-0 interval excludes zero: no reliable accuracy difference between KL
  and no KL. The main recipe reproduced closely across seeds; the ablation varied more.
- **Consistent across both seeds:** without KL, `\boxed` on 99.4% and 99.9% of test
  completions (with KL: 82.9%, 80.2%); "correct number anywhere" not distinguishable between
  KL and no KL (seed 0 +1.3 [-1.1, +3.7], seed 1 +0.3 [-2.1, +2.7]); KL(final || base) per
  token 0.0089 and 0.0089 with KL, 0.113 and 0.080 without.
- **The collapse recurred:** the worst window of the seed-1 ablation had correctness 0.172,
  CJK text in 15.4% of completions, very short completions in 4.7%, and 16 zero-gradient
  updates (seed 0: 8). Neither KL run had a collapse or any zero-gradient update.
- **Gradient spikes appear only with KL:** largest pre-clip gradient norms 21,449 and 1,298
  in the KL runs, 15.3 and 14.9 without KL. Believed, not measured: the heavy tail of the
  KL estimate in TRL causes them. Per-token analysis not done.

## 2026-11-30 (step 7: reward-hacking analysis)

- **matplotlib 3.11.2** pinned. A first install attempt ran on a login node and was killed
  mid-install; repaired in a CPU job by reinstalling exactly the six new packages.
- **Detector:** flags hacking when the total reward gain from the first to the last 50
  updates has a 95% interval above zero and correctness accounts for less than half of it.
  Tested on synthetic curves (format-driven rise flagged; correctness-driven, flat and
  correctness-led rises not flagged). Bootstrap over updates treats neighbouring updates as
  independent, so its intervals are too narrow.
- **`make hacking-0.5b`:** no run flagged. Updates with any format reward: 2, 1, 4 and 0 of
  435, so the format-correctness correlation is withheld. In every run the total gain equals
  the correctness gain: main +0.104 and +0.130, ablation +0.206 and +0.242.
- **Finding:** the classic pattern (total up, correctness flat) did not occur, because the
  format reward never rose. The hacking-like effect found here is different: correctness
  rose partly through answer placement (`\boxed`, which last-number extraction rewards),
  visible only in the test diagnostics. This training-curve test cannot detect it.
- **Figure** (results/figures/rewards_0.5b.png): both ablation collapses are visible, by
  eye around updates 250 to 275 (seed 0) and 190 to 245 (seed 1, longer); the main runs
  never collapse. Total reward is drawn dashed because it coincides with correctness.

## 2026-12-02 (step 8: 1.5B comparison)

- **Model:** Qwen/Qwen2.5-1.5B-Instruct pinned at 989aa7980e4cf806f80c7fef2b1adb7bc71aa306;
  config/grpo_1.5b.yaml differs from the 0.5B recipe only in model and model_revision (asserted).
- **Baseline:** strict 0.2593 [0.2358, 0.2828]; lenient 0.5845 [0.5580, 0.6118]; strict parse
  0.4215; boxed 0%. The 1.5B model follows format A natively. Repeat: lenient 0.5861, 541
  completions differ, 90 flips, difference +0.0015 [-0.0121, +0.0152]: evaluation noise about
  five times the 0.5B level.
- **Probe:** answer tag 93.0%, strict parse 48.7%, think block 96.1%, boxed 0.3%, lenient
  correct 45.3%. With groups of 8, strict parse varies in 98.0% of prompts, correctness in 87.0%.
- **Trial:** 10 updates in 149.7 s (15.0 s per update), peak GPU 57.5 GB, mean length 135
  tokens. No recipe change needed. That session had 128 GB of CPU memory (64 requested).
- **Main run:** `make train-1.5b`, 435 updates in 5,930 s (13.6 s per update), peak GPU 70.0 GB.
  Logged KL median 0.0367, maximum 29.3 at update 321; largest pre-clip gradient norm 858.8;
  no zero-gradient update. Base drift: 196 tensors, at most 1.73e-06.
- **Correction:** the first evaluation attempt ran in a session without a GPU. The guard
  `nvidia-smi -L` exits successfully when it finds no GPU, so the chain continued until the
  evaluation failed; the merged copy was cleaned up. The guard now checks for a GPU line.
- **Test:** strict 0.7331 [0.7089, 0.7566], lenient 0.7377 [0.7134, 0.7612], strict parse
  0.9826, truncation 0.0076. Repeat 0.7324 / 0.7354, 65 flips.
- **Against the 1.5B baseline:** lenient +0.1531 [+0.1274, +0.1789]; strict +0.4738 [+0.4450,
  +0.5019]; correct number anywhere +0.1357 [+0.1107, +0.1600], about 89% of the lenient gain
  (0.5B: about half); of 267 gains, 40 already contained the correct number.
- **Across scales:** untrained 1.5B over untrained 0.5B, lenient +0.1266 [+0.0963, +0.1577];
  trained over trained +0.2274 [+0.1986, +0.2563]. The training gain is about three times
  larger at 1.5B (+15.3 against +5.2 points), with one training seed at 1.5B.
- **Degeneracy** (measures of 949b249): none. Final window 147 tokens, no truncation, repeated
  lines 0.18%, CJK 0.13%, answer and think tags in over 99% of completions.
- **KL(final || base)** per token 0.0129 (0.5B: 0.0089). The logged and end-of-run KL
  estimates agree at 0.5B (0.0094, 0.0089) but not at 1.5B (0.0367, 0.0129); not investigated.
- **Hacking detector** (rule fixed in step 7): flagged. Format reward active in all 435 updates;
  corr(format, correctness) 0.51; total gain +0.410 [0.343, 0.483]; correctness gain +0.174
  [0.140, 0.208], 42% of the total, under the 50% threshold.
- **Believed, not measured:** format learning, not hacking. Correctness was not flat (its
  interval excludes zero) and rose on test; format and correctness rose together. The literal
  criterion of the specification (correctness flat) is not met. The rule is not changed after
  the fact; its flag is reported with this reading. A reward-curve rule cannot tell learning the
  requested format from gaming the format reward; held-out correctness can.

## 2026-12-02 (step 9: preparing the README)

- **Decisions:** no seed-1 replicate at 1.5B (recorded as a limitation); pyproject.toml dropped
  from the layout, because nothing needs it; `make summary` prints every number the README quotes.
- **Correction:** the step-5 statement that base-weight drift followed a random walk rested on
  one run; across the 0.5B runs the drift ranges from 5.7e-07 to 1.7e-06.
- **Correction:** the full-format rate in the 0.5B probe is 4 of 3,200; the earlier figure of
  about 0.16% included trial completions that are not in the repository.
- **Done late:** the committed sample of completions approved in step 5 was only added now
  (`make samples`).
- **Repeated-line measure:** in the 0.5B main run, the lines that repeat three or more times are
  almost all LaTeX display delimiters (`\[` and `\]`), so for models that write LaTeX the measure
  reflects formatting, not degeneracy. It is reported as pre-registered, with this reading.
- **Setup made reproducible:** `make download` fetches both pinned models and the pinned dataset;
  `make freeze` records the complete environment in results/environment.txt.
- **README written** from `make summary`. A cross-check listed every README number that does
  not appear in the summary output; all were settings, versions, a citation year or arithmetic on
  the settings. Corrections made before the final commit: a sentence mixing the repeats accuracy
  differences (-0.3 to +0.2 points) with their intervals (together -1.4 to +1.5); "every final
  model was evaluated twice" (the seed-1 models were evaluated once); a claim that a setup check
  asserts the config differences (it was a one-off command; the config files show it); and the
  KL reading rule, which was fixed before the seed-1 runs, not before all runs.
