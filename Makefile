# Entry points for every result in this repository; run from the repository root.
# PROJECT, PYTHON, HF_HOME and VLLM_CACHE_ROOT default to this project's paths on
# the Explorer cluster. Override them on the command line, for example:
#   make smoke PYTHON=python HF_HOME=$HOME/hf_cache VLLM_CACHE_ROOT=$HOME/vllm_cache
PROJECT ?= /projects/ImaniLab/hosseini.ha/grpo-small-scale
PYTHON ?= $(PROJECT)/venv/bin/python
HF_HOME ?= $(PROJECT)/hf_cache
VLLM_CACHE_ROOT ?= $(PROJECT)/vllm_cache

# Recipe lines start with ">" instead of a tab, so a file whose tabs were turned
# into spaces by pasting or by an editor cannot silently break.
.RECIPEPREFIX = >

# LD_LIBRARY_PATH cleared: torch loads the CUDA libraries bundled with it.
# HF_HUB_OFFLINE=1: nothing is downloaded or re-resolved during a run, so the
#   trainer and vLLM both load the cached, pinned model version.
# VLLM_CACHE_ROOT: vLLM's compile cache stays out of the home directory.
RUN = env LD_LIBRARY_PATH= HF_HOME=$(HF_HOME) HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=$(VLLM_CACHE_ROOT) $(PYTHON)

.PHONY: test smoke baseline baseline-repeat format-probe trial logprob-check train-0.5b eval-0.5b eval-0.5b-repeat compare-0.5b val-curve-0.5b compare-0.5b-val train-ablation eval-ablation eval-ablation-repeat compare-ablation generations-0.5b kl-0.5b examples-0.5b train-0.5b-seed1 train-ablation-seed1 eval-seed1 compare-seed1 generations-seed1 kl-seed1 hacking-0.5b baseline-1.5b baseline-1.5b-repeat compare-1.5b-baseline-repeat format-probe-1.5b trial-1.5b train-1.5b eval-1.5b eval-1.5b-repeat compare-1.5b generations-1.5b kl-1.5b hacking-1.5b compare-baseline-repeat summary samples download freeze

# Step 2: the pinned stack end to end on one GPU; writes results/runs/<UTC>_smoke/.
smoke:
> $(RUN) -m src.smoke_test
# Unit tests; CPU only, no GPU needed.
test:
> $(RUN) -m pytest -q -rx tests

# Step 4: the untrained model on the held-out test split.
baseline:
> $(RUN) -m src.evaluate --split test --out results/baseline.json

# Step 4 check: the same evaluation again, to measure run-to-run variation.
baseline-repeat:
> $(RUN) -m src.evaluate --split test --out results/runs/baseline_repeat.json

# Step 5 input: format and signal rates under training-time sampling.
format-probe:
> $(RUN) -m src.analysis format-probe --out results/runs/format_probe_0.5b.json

# Step 5 trial: 10 updates with the real configuration, to measure time and memory.
trial:
> $(RUN) -m src.train_grpo --config config/base.yaml config/grpo.yaml --run trial_0.5b --max-steps 10 --overwrite --output-root $(PROJECT)/runs

# Before the main run: vLLM vs trainer log-probs, and the weight-sync check.
logprob-check:
> $(RUN) -m src.train_grpo --config config/base.yaml config/grpo.yaml --run logprob_check_0.5b --max-steps 10 --logprob-check 64 --overwrite --output-root $(PROJECT)/runs

# Step 5: the main 0.5B GRPO run (one pass over the training pool).
train-0.5b:
> $(RUN) -m src.train_grpo --config config/base.yaml config/grpo.yaml --run grpo_0.5b --output-root $(PROJECT)/runs

# Step 5 result: the trained 0.5B model on the held-out test split.
eval-0.5b:
> $(RUN) -m src.evaluate --split test --adapter $(PROJECT)/runs/grpo_0.5b/checkpoints/final --merge-dir $(PROJECT)/merged --out results/grpo_0.5b.json

# The same evaluation again, for its run-to-run variation.
eval-0.5b-repeat:
> $(RUN) -m src.evaluate --split test --adapter $(PROJECT)/runs/grpo_0.5b/checkpoints/final --merge-dir $(PROJECT)/merged --out results/runs/grpo_0.5b/test_repeat.json

# Step 5 comparison: baseline vs trained, and trained vs its repeat, on the same problems.
compare-0.5b:
> $(RUN) -m src.analysis compare --before results/baseline.json --after results/grpo_0.5b.json --out results/runs/compare_0.5b.json
> $(RUN) -m src.analysis compare --before results/grpo_0.5b.json --after results/runs/grpo_0.5b/test_repeat.json --out results/runs/compare_0.5b_repeat.json

# Step 5 curve: the base model and every saved checkpoint on the validation split.
val-curve-0.5b:
> $(RUN) -m src.evaluate --split val --out results/runs/grpo_0.5b/val/checkpoint-0.json
> for c in $(PROJECT)/runs/grpo_0.5b/checkpoints/checkpoint-* $(PROJECT)/runs/grpo_0.5b/checkpoints/final; do $(RUN) -m src.evaluate --split val --adapter $$c --merge-dir $(PROJECT)/merged --out results/runs/grpo_0.5b/val/$$(basename $$c).json || exit 1; done

# Step 5 curve check: base vs final adapter on the validation split, paired.
compare-0.5b-val:
> $(RUN) -m src.analysis compare --before results/runs/grpo_0.5b/val/checkpoint-0.json --after results/runs/grpo_0.5b/val/final.json --out results/runs/compare_0.5b_val.json

# Step 6: the KL ablation, identical to train-0.5b except beta = 0.
train-ablation:
> $(RUN) -m src.train_grpo --config config/base.yaml config/grpo.yaml config/ablation_no_kl.yaml --run ablation_no_kl --output-root $(PROJECT)/runs

# Step 6: the KL ablation on the held-out test split, twice.
eval-ablation:
> $(RUN) -m src.evaluate --split test --adapter $(PROJECT)/runs/ablation_no_kl/checkpoints/final --merge-dir $(PROJECT)/merged --out results/ablation_no_kl.json
eval-ablation-repeat:
> $(RUN) -m src.evaluate --split test --adapter $(PROJECT)/runs/ablation_no_kl/checkpoints/final --merge-dir $(PROJECT)/merged --out results/runs/ablation_no_kl/test_repeat.json

# Step 6 comparisons: against the baseline, against the main run, and against its repeat.
compare-ablation:
> $(RUN) -m src.analysis compare --before results/baseline.json --after results/ablation_no_kl.json --out results/runs/compare_ablation_vs_baseline.json
> $(RUN) -m src.analysis compare --before results/grpo_0.5b.json --after results/ablation_no_kl.json --out results/runs/compare_ablation_vs_main.json
> $(RUN) -m src.analysis compare --before results/ablation_no_kl.json --after results/runs/ablation_no_kl/test_repeat.json --out results/runs/compare_ablation_repeat.json

# Step 6 degeneracy measures (fixed in commit 949b249), both runs side by side.
generations-0.5b:
> $(RUN) -m src.analysis generations --runs grpo_0.5b ablation_no_kl --output-root $(PROJECT)/runs --out results/runs/generations_0.5b.json

# Step 6: KL(final || base) for each run, estimated from its last completions.
kl-0.5b:
> $(RUN) -m src.analysis kl-from-base --run grpo_0.5b --output-root $(PROJECT)/runs --out results/runs/kl_from_base_grpo_0.5b.json
> $(RUN) -m src.analysis kl-from-base --run ablation_no_kl --output-root $(PROJECT)/runs --out results/runs/kl_from_base_ablation_no_kl.json

# Step 6: the same three seeded test problems across baseline, main and ablation.
examples-0.5b:
> $(RUN) -m src.analysis examples --evals results/baseline.json results/grpo_0.5b.json results/ablation_no_kl.json --out results/runs/examples_0.5b.json

# Step 6 replicates: both recipes with training seed 1.
train-0.5b-seed1:
> $(RUN) -m src.train_grpo --config config/base.yaml config/grpo.yaml config/seed1.yaml --run grpo_0.5b_seed1 --output-root $(PROJECT)/runs
train-ablation-seed1:
> $(RUN) -m src.train_grpo --config config/base.yaml config/grpo.yaml config/ablation_no_kl.yaml config/seed1.yaml --run ablation_no_kl_seed1 --output-root $(PROJECT)/runs
eval-seed1:
> $(RUN) -m src.evaluate --split test --adapter $(PROJECT)/runs/grpo_0.5b_seed1/checkpoints/final --merge-dir $(PROJECT)/merged --out results/runs/grpo_0.5b_seed1/test.json
> $(RUN) -m src.evaluate --split test --adapter $(PROJECT)/runs/ablation_no_kl_seed1/checkpoints/final --merge-dir $(PROJECT)/merged --out results/runs/ablation_no_kl_seed1/test.json
compare-seed1:
> $(RUN) -m src.analysis compare --before results/baseline.json --after results/runs/grpo_0.5b_seed1/test.json --out results/runs/compare_seed1_main_vs_baseline.json
> $(RUN) -m src.analysis compare --before results/baseline.json --after results/runs/ablation_no_kl_seed1/test.json --out results/runs/compare_seed1_ablation_vs_baseline.json
> $(RUN) -m src.analysis compare --before results/runs/grpo_0.5b_seed1/test.json --after results/runs/ablation_no_kl_seed1/test.json --out results/runs/compare_seed1_ablation_vs_main.json
generations-seed1:
> $(RUN) -m src.analysis generations --runs grpo_0.5b_seed1 ablation_no_kl_seed1 --output-root $(PROJECT)/runs --out results/runs/generations_0.5b_seed1.json
kl-seed1:
> $(RUN) -m src.analysis kl-from-base --run grpo_0.5b_seed1 --output-root $(PROJECT)/runs --out results/runs/kl_from_base_grpo_0.5b_seed1.json
> $(RUN) -m src.analysis kl-from-base --run ablation_no_kl_seed1 --output-root $(PROJECT)/runs --out results/runs/kl_from_base_ablation_no_kl_seed1.json

# Step 7: reward components over training, the hacking detector, and the figure.
hacking-0.5b:
> $(RUN) -m src.analysis hacking --runs grpo_0.5b grpo_0.5b_seed1 ablation_no_kl ablation_no_kl_seed1 --out results/runs/hacking_0.5b.json --figure results/figures/rewards_0.5b.png

# Step 8: the untrained 1.5B model on the held-out test split, twice.
baseline-1.5b:
> $(RUN) -m src.evaluate --config config/base.yaml config/grpo_1.5b.yaml --split test --out results/baseline_1.5b.json
baseline-1.5b-repeat:
> $(RUN) -m src.evaluate --config config/base.yaml config/grpo_1.5b.yaml --split test --out results/runs/baseline_1.5b_repeat.json
compare-1.5b-baseline-repeat:
> $(RUN) -m src.analysis compare --before results/baseline_1.5b.json --after results/runs/baseline_1.5b_repeat.json --out results/runs/compare_baseline_1.5b_repeat.json

# Step 8 diagnostic: format and signal rates of the 1.5B model under training-time sampling.
format-probe-1.5b:
> $(RUN) -m src.analysis format-probe --config config/base.yaml config/grpo_1.5b.yaml --out results/runs/format_probe_1.5b.json

# Step 8 trial: 10 updates of the 1.5B run, to measure time and memory.
trial-1.5b:
> $(RUN) -m src.train_grpo --config config/base.yaml config/grpo.yaml config/grpo_1.5b.yaml --run trial_1.5b --max-steps 10 --overwrite --output-root $(PROJECT)/runs

# Step 8: the main 1.5B run, the same recipe as train-0.5b.
train-1.5b:
> $(RUN) -m src.train_grpo --config config/base.yaml config/grpo.yaml config/grpo_1.5b.yaml --run grpo_1.5b --output-root $(PROJECT)/runs

# Step 8: the trained 1.5B model on the held-out test split, twice.
eval-1.5b:
> $(RUN) -m src.evaluate --config config/base.yaml config/grpo_1.5b.yaml --split test --adapter $(PROJECT)/runs/grpo_1.5b/checkpoints/final --merge-dir $(PROJECT)/merged --out results/grpo_1.5b.json
eval-1.5b-repeat:
> $(RUN) -m src.evaluate --config config/base.yaml config/grpo_1.5b.yaml --split test --adapter $(PROJECT)/runs/grpo_1.5b/checkpoints/final --merge-dir $(PROJECT)/merged --out results/runs/grpo_1.5b/test_repeat.json

# Step 8 comparisons: 1.5B trained vs its baseline and its repeat; across scales, trained and untrained.
compare-1.5b:
> $(RUN) -m src.analysis compare --before results/baseline_1.5b.json --after results/grpo_1.5b.json --out results/runs/compare_1.5b.json
> $(RUN) -m src.analysis compare --before results/grpo_1.5b.json --after results/runs/grpo_1.5b/test_repeat.json --out results/runs/compare_1.5b_repeat.json
> $(RUN) -m src.analysis compare --before results/grpo_0.5b.json --after results/grpo_1.5b.json --out results/runs/compare_trained_0.5b_vs_1.5b.json
> $(RUN) -m src.analysis compare --before results/baseline.json --after results/baseline_1.5b.json --out results/runs/compare_baselines_0.5b_vs_1.5b.json

# Step 8: degeneracy measures, KL from the base, and the reward-hacking analysis for 1.5B.
generations-1.5b:
> $(RUN) -m src.analysis generations --runs grpo_1.5b --output-root $(PROJECT)/runs --out results/runs/generations_1.5b.json
kl-1.5b:
> $(RUN) -m src.analysis kl-from-base --config config/base.yaml config/grpo_1.5b.yaml --run grpo_1.5b --output-root $(PROJECT)/runs --out results/runs/kl_from_base_grpo_1.5b.json
hacking-1.5b:
> $(RUN) -m src.analysis hacking --runs grpo_1.5b --out results/runs/hacking_1.5b.json --figure results/figures/rewards_1.5b.png

# Step 4 check, as a target: the 0.5B baseline against its repeat.
compare-baseline-repeat:
> $(RUN) -m src.analysis compare --before results/baseline.json --after results/runs/baseline_repeat.json --out results/runs/compare_baseline_repeat.json

# Step 9: every number the README quotes, printed from the committed result files.
summary:
> $(RUN) -m src.analysis summary

# A small rule-chosen sample of each run's logged completions, committed so the generations can be inspected.
samples:
> $(RUN) -m src.analysis samples --runs grpo_0.5b grpo_0.5b_seed1 ablation_no_kl ablation_no_kl_seed1 grpo_1.5b --output-root $(PROJECT)/runs

# Setup: fetch both pinned models and the pinned dataset (online; every other target runs offline).
download:
> env LD_LIBRARY_PATH= HF_HOME=$(HF_HOME) $(PYTHON) -m src.data

# Record the complete installed environment.
freeze:
> $(PYTHON) -m pip freeze --disable-pip-version-check > results/environment.txt
