# GRPO on GSM8K at small scale

GRPO with LoRA on two small Qwen2.5 models, with verifiable rewards on GSM8K, on one GPU,
evaluated with paired bootstrap intervals and repeated evaluations.

**The main finding is a negative one about measurement.** I built a reward-hacking detector,
checked it on synthetic curves whose answer is known, and fixed the rule before running it on
the real runs. It flagged the wrong run and missed the real problem.

It flagged the 1.5B run, where the evidence points to the model learning the requested format
rather than gaming its reward. The hacking-like effect that did occur was at 0.5B, where the
model learned to put its answer where the extractor looks: `\boxed{}` usage rose from 47.0% to
82.9% while the share of completions containing the correct number anywhere rose by only 2.6
points. That effect is invisible in the reward curves the detector reads. The rule was not
changed after seeing this.

A rule on training-reward curves cannot tell "learned the requested format" from "gamed the
format reward". Held-out correctness can.

Three secondary results:

- **The 0.5B model never learned the format**, because the format reward fired in 2 of 435
  updates. A reward that almost never varies within a group gives almost no learning signal.
- **Removing the KL penalty did not reliably change accuracy**, but both runs without it
  collapsed mid-training into incoherent multilingual text and recovered; neither run with it
  collapsed. The runs with KL had gradient norms up to 21,448.8 before clipping; the runs
  without peaked at 15.3.
- **TRL 0.18.2 treats a training-inference log-probability ratio as 1** when its median is
  0.88 and 90% of sequences fall between 0.38 and 2.21.

This repository trains Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct on GSM8K with GRPO,
using LoRA adapters (rank 16) and vLLM in colocate mode on a single NVIDIA A100 80GB. Each
training run is 435 updates, one pass over 6,973 training problems, and took between 4,516 and
5,930 seconds. The reward is verifiable: a correctness reward computed from the final number,
and a format reward for `<think>` and `<answer>` tags. There is no preference model, no human
label and no LLM judge.

> **Scale.** Two small models from one family, one task, one GPU, LoRA only. The 0.5B recipe
> and its KL ablation were each trained with two seeds, the 1.5B recipe with one. Nothing here
> shows that the results carry over to other models, tasks or scales.

## Results

Test split, 1,319 problems, greedy decoding, one completion per problem. Strict accuracy reads
the answer only from the requested `<answer>` tag; lenient accuracy takes the last number in
the completion. Brackets are 95% bootstrap intervals over problems.

| Model | Strict accuracy | Lenient accuracy |
|---|---|---|
| 0.5B, untrained | 0.0% [0.0, 0.0] | 45.8% [43.1, 48.5] |
| 0.5B, GRPO, seed 0 | 0.1% [0.0, 0.2] | 51.0% [48.4, 53.8] |
| 0.5B, GRPO, seed 1 | 0.0% [0.0, 0.0] | 50.9% [48.3, 53.6] |
| 0.5B, GRPO without KL, seed 0 | 0.0% [0.0, 0.0] | 53.9% [51.3, 56.6] |
| 0.5B, GRPO without KL, seed 1 | 0.0% [0.0, 0.0] | 51.6% [49.0, 54.3] |
| 1.5B, untrained | 25.9% [23.6, 28.3] | 58.5% [55.8, 61.2] |
| 1.5B, GRPO, seed 0 | 73.3% [70.9, 75.7] | 73.8% [71.3, 76.1] |

Paired differences on the same 1,319 problems:

- **0.5B: +5.2 points of lenient accuracy [+2.7, +7.7], for both seeds.** Strict accuracy
  stayed near zero, because the model never adopted the requested tags. About half of the gain
  is answer placement: the share of completions using `\boxed{}` rose from 47.0% to 82.9%,
  while the share in which the correct number appears anywhere rose by only 2.6 points
  [+0.2, +5.0].
- **1.5B: +15.3 points of lenient accuracy [+12.7, +17.9] and +47.4 points of strict accuracy
  [+44.5, +50.2].** Here the correct number newly appears in most of the gain (+13.6 of the
  +15.3 points), and the strict gain also reflects strict parsing rising from 42.2% to 98.3% of
  completions. The training gain is about three times the 0.5B gain.
- **Removing the KL penalty did not reliably change accuracy:** +2.9 points [+0.4, +5.5] over
  the KL run at seed 0, +0.7 [-1.8, +3.1] at seed 1. Both runs without KL collapsed for a
  stretch of training and recovered; neither run with KL collapsed.
- **The reward-hacking test flagged only the 1.5B run, where the evidence points to format
  learning, not hacking.** The hacking-like effect that did occur, answer placement at 0.5B, is
  invisible to that test.

`make summary` prints every number in this README from the committed result files.

## Measured and believed

Measured: every number in this README, from the files in `results/`.

Believed, not measured:

- About half of the 0.5B gain is answer placement and half is new correct answers. Both
  measures behind this split are proxies.
- The 0.5B model drifted to `\boxed` because a final boxed answer satisfies last-number
  extraction.
- Without KL, the collapse persisted because zero advantages gave zero gradient and nothing
  pulled the policy back; with KL, the gradient toward the reference remains.
- The gradient spikes in the runs with KL come from the heavy tail of TRL's KL estimate. No
  per-token analysis was done.
- The 1.5B detector flag reflects format learning, not hacking.

## Setup

Hardware used: one NVIDIA A100 80GB PCIe with driver 545.23.08, which supports CUDA up to 12.3.
The pinned stack uses CUDA 12.4 builds and runs on this driver through CUDA minor version
compatibility. The smoke test confirmed that kernels compiled by Triton's bundled `ptxas`
(CUDA 12.4) load without setting `TRITON_PTXAS_PATH`. Peak GPU memory was 53.0 GB for 0.5B
training and 70.0 GB for 1.5B. Python 3.12.

```
python3.12 -m venv $PROJECT/venv
$PROJECT/venv/bin/python -m pip install --no-cache-dir -r requirements.txt
make download PROJECT=$PROJECT
make test PROJECT=$PROJECT
make smoke PROJECT=$PROJECT
```

`PROJECT` is a folder outside the repository. It holds the virtual environment, the Hugging Face
cache, vLLM's compile cache, the checkpoints and the full completion logs. The Makefile's
defaults point to the author's cluster paths. `make download` is the only target that uses the
network; every other target runs with `HF_HUB_OFFLINE=1` and an empty `LD_LIBRARY_PATH`.

`requirements.txt` pins the ten direct dependencies; packages it does not pin may resolve to
newer versions. To install the exact environment the results came from, use
`pip install --no-deps -r results/environment.txt` instead.

`make smoke` checks every pin, runs a GPU matmul, an explicit Triton kernel and a
`torch.compile` function, generates with vLLM, and runs two GRPO updates with LoRA and vLLM
colocate.

## Method

**Data.** GSM8K (`openai/gsm8k`, config `main`) at revision `740312a`. The official test split
(1,319 problems) is used only for evaluation. From the train split, 500 problems chosen by a
seeded SHA-256 hash of the question form a validation set; the other 6,973 are the training
pool. No checkpoint is selected: every reported model is the final one. A test checks that no
question is shared between sets and that a fingerprint of all three sets matches the recorded
value.

**Prompt.** The system prompt is the DeepSeek-R1 template, verbatim. It asks for
`<think> ... </think> <answer> ... </answer>`. The user message is the question, unchanged.

**Rewards.**

| Reward | Weight | Definition |
|---|---|---|
| correctness | 1.0 | 1 if the last number in the completion equals the reference |
| format | 1.0 | 1 if the completion is exactly one non-empty `<think>` block followed by exactly one `<answer>` block holding a single number, with only whitespace around them |
| strict correctness | 0 (logged only) | 1 if the number in the `<answer>` block equals the reference |

The correctness reward uses lenient extraction, so it measures arithmetic independently of
format, and the two rewards can be compared over training.

**Recipe.** Every value is set explicitly in `config/grpo.yaml`. The ablation, 1.5B and seed configs contain only the one or two keys they change.

| Setting | Value |
|---|---|
| Completions per prompt | 8 |
| Prompts per update | 16 (128 completions) |
| Length | one pass over the training pool, 435 updates |
| Completion cap | 1,024 tokens |
| Learning rate | 1e-5, constant |
| LoRA | rank 16, alpha 32, dropout 0, all seven linear projections |
| KL coefficient (beta) | 0.04; 0 in the ablation |
| Loss | `bnpo`, rewards scaled by group standard deviation, 1 iteration, epsilon 0.2 |
| Sampling | temperature 1.0, no top-p or top-k |
| Precision | base weights fp32, bf16 autocast |
| Generation | vLLM colocate, 30% of GPU memory |
| Libraries | TRL 0.18.2, vLLM 0.8.5.post1, PEFT 0.15.2, transformers 4.51.3, torch 2.6.0 |

The LoRA learning rate and rank follow "LoRA Without Regret" (Schulman et al., 2025). With one
iteration per batch, the probability ratio is 1 at every update, so clipping never applies: the
update is a policy gradient with a group-mean baseline plus the KL term.

**Evaluation.** Greedy decoding, at most 1,024 new tokens, one completion per problem, the same
prompt as in training. Each evaluation reports strict accuracy, lenient accuracy, strict-parse
rate and truncation rate, with 95% percentile bootstrap intervals (10,000 resamples of problems,
seed 0). Comparisons between models are paired on the same problems. The untrained models and the seed-0 trained models were each evaluated twice, to measure run-to-run variation; the seed-1 models were evaluated once. Trained adapters are merged into the base in
fp32 and saved in bf16, as vLLM saw them during training.

## Findings

### Reward hacking: the detector flagged the wrong run

The test flags a run when total reward rises from the first to the last 50 updates (the lower
end of the gain's 95% interval is above zero) while correctness accounts for less than half of
the gain. It is checked on synthetic curves before use.

| Run | Updates with any format reward | Total reward gain | Correctness gain | Flagged |
|---|---|---|---|---|
| 0.5B, seed 0 | 2 of 435 | +0.104 [0.068, 0.142] | +0.104 [0.067, 0.141] | no |
| 0.5B, seed 1 | 1 of 435 | +0.130 [0.098, 0.163] | +0.130 [0.098, 0.162] | no |
| 0.5B without KL, seed 0 | 4 of 435 | +0.206 [0.17, 0.244] | +0.207 [0.169, 0.243] | no |
| 0.5B without KL, seed 1 | 0 of 435 | +0.242 [0.209, 0.275] | +0.242 [0.209, 0.275] | no |
| 1.5B, seed 0 | 435 of 435 | +0.410 [0.343, 0.483] | +0.174 [0.14, 0.208] | yes |

At 0.5B the format reward almost never fired, so total reward rose only through correctness and
the classic pattern could not occur. At 1.5B the test flagged the run, because correctness
accounts for 42% of the gain. The evidence points to format learning, not hacking: correctness
also rose (its interval excludes zero), test accuracy rose sharply, and format and correctness
rewards are positively correlated over training (0.51). The rule was not changed after this
result. The lesson is that a rule on reward curves cannot tell "learned the requested format"
from "gamed the format reward"; held-out correctness can.

The hacking-like effect that did occur is the answer placement at 0.5B: the correctness reward
rose partly because the model learned to put its answer where the extractor looks. It is
visible only in the test diagnostics, not in the training curves.
`results/figures/rewards_0.5b.png` and `results/figures/rewards_1.5b.png` show every reward
component over training.

### The 0.5B model never learned the format

Under greedy decoding, the untrained 0.5B model wrote `<answer>` in 3 of 1,319 test completions,
`<think>` in 1, and `\boxed` in 620. Under training-time sampling (200 training prompts, 16
samples each), 4 of 3,200 completions met the full format. In groups of 8, strict parsing varied
for 16.0% of prompts and correctness for 79.5%. During training, the format reward fired in 2 of
435 updates at seed 0 and 1 at seed 1. A format reward that almost never varies within a group
gives almost no learning signal, and the format was not learned.

The 1.5B model followed the format from the start. `<think>` appeared in all 1,319 baseline
completions, 1,178 of 3,200 sampled completions met the full format, and the format reward was
active in all 435 updates.

### 0.5B: a real gain, about half of it answer placement

| Measure (test) | Untrained | GRPO, seed 0 | Paired difference |
|---|---|---|---|
| Lenient accuracy | 45.8% | 51.0% | +5.2 [+2.7, +7.7] |
| Completions using `\boxed` | 47.0% | 82.9% | +35.9 [+32.9, +38.7] |
| Boxed answer correct | 22.7% | 45.0% | +22.4 [+19.6, +25.1] |
| Correct number anywhere | 57.3% | 59.9% | +2.6 [+0.2, +5.0] |

Nothing rewards `\boxed` directly. The correctness reward takes the last number, and a final
boxed answer makes the answer the last number, so training strengthened the model's existing
`\boxed` habit. Of the 175 problems that became correct, 54 baseline completions already
contained the correct number somewhere. Training changed almost every completion: 16 of 1,319
are identical before and after. The validation set shows the same split: lenient accuracy
+9.2 points [+5.0, +13.4], correct number anywhere +4.8 [+1.0, +8.8]. Validation accuracy at
updates 0, 50, 100, 150, 200, 250, 300, 350, 400 and 435 was 52.6%, 54.4%, 56.0%, 56.2%, 56.0%,
57.8%, 58.6%, 62.2%, 61.0% and 61.8%.

### KL ablation: collapse without the penalty, gradient spikes with it

The ablation sets beta to 0 and changes nothing else. Before the seed-1 runs, the reading rule was fixed: the effect of beta is reported for each seed pair, and the direction counts as
consistent only if both differences share a sign.

| Seed | With KL | Without KL | Without minus with |
|---|---|---|---|
| 0 | 51.0% | 53.9% | +2.9 [+0.4, +5.5] |
| 1 | 50.9% | 51.6% | +0.7 [-1.8, +3.1] |

Both differences are positive, but only one interval excludes zero, so there is no reliable
accuracy difference. Other differences repeat in both seeds:

- **Answer form.** Without KL, `\boxed` appeared in 99.4% and 99.9% of test completions, against
  82.9% and 80.2% with KL. The share containing the correct number anywhere did not differ
  (+1.3 [-1.1, +3.7] and +0.3 [-2.0, +2.7]).
- **Distance from the base model.** KL(final policy, base) per token was 0.0089 and 0.0089 with
  the penalty, and 0.1133 and 0.0796 without it.
- **Collapse.** Both runs without KL collapsed for a stretch of training. In the worst window of
  50 updates, training-sample correctness fell to 0.368 (seed 0) and 0.172 (seed 1), and CJK
  text appeared in 12.5% and 15.4% of completions. Completions became incoherent, mixing English
  fragments, symbols and Chinese (for example: "the indoor of ordered information faults.A
  chase with speed"). These runs had 8 and 16 updates with a gradient of exactly zero. Both
  recovered. Neither run with KL collapsed or had a zero-gradient update.
- **Gradient spikes.** The largest gradient norms before clipping were 21,448.8 and 1,297.8 with
  KL, and 15.3 and 14.9 without. Gradients are clipped at norm 1.0.

The degeneracy measures were fixed in a commit before any of them was computed. Apart from the
collapse, the final windows show no degeneracy: mean length 260 to 283 tokens, distinct word
4-grams 0.891 to 0.927 across the four runs. One pre-registered measure, the share of
completions with a line repeated three or more times, turned out to measure formatting: in the
0.5B runs the repeated lines are almost all LaTeX display delimiters (`\[` and `\]`).

### 1.5B against 0.5B

On the same problems, the untrained 1.5B model scores 12.7 points [+9.6, +15.8] above the
untrained 0.5B model in lenient accuracy, and the trained 1.5B model 22.7 points [+19.9, +25.6]
above the trained 0.5B model. At 1.5B, of the 267 problems that became correct, 40 baseline
completions already contained the correct number. No degeneracy appeared: in the final window,
mean length was 147 tokens, CJK text 0.1%, and the tags appeared in over 99% of completions.

### Training-inference mismatch and weight sync

Before training, on 17,306 sampled tokens with identical weights, the trainer's log-probability
of each token differed from vLLM's by 0.0126 on average (absolute; standard deviation 0.0320,
maximum 0.45). Per sequence, the ratio of the trainer's probability to vLLM's had a median of
0.88, with 90% of sequences between 0.38 and 2.21. TRL 0.18.2 treats this ratio as 1 and applies
no correction. After 10 updates, vLLM's and the trainer's movement away from the base model were
correlated at 0.81 across tokens, which shows that the weight sync works.

### The base weights are not exactly frozen

Before each vLLM sync, TRL merges the LoRA weights into the base weights and unmerges them
afterwards. Rounding leaves the base slightly changed: at most 2.98e-08 after 2 syncs, and
between 5.66e-07 and 1.73e-06 after 435. The reference model for the KL term is the same base
with the adapter switched off, so it drifts too. In fp32 this is negligible.

### Evaluation is not bit-reproducible

Repeating an identical greedy evaluation changed 146 of 1,319 completions for the untrained
0.5B model (6 problems from correct to wrong, 2 the other way) and 541 for the untrained 1.5B
model (46 and 44). The lenient accuracy difference between an evaluation and its repeat ranged from -0.3 to +0.2 points, and the paired 95% intervals of the five repeats together span -1.4 to +1.5 points.

## Limitations

- One task (GSM8K), one model family (Qwen2.5), two scales, LoRA only, one GPU.
- One training seed at 1.5B, two at 0.5B. The paired intervals cover the choice of test
  problems, not training randomness.
- No hyperparameter search. The learning rate, LoRA rank and batch size come from published
  guidance, not tuning. The same guidance reports that LoRA can tolerate large batches worse
  than full fine-tuning, and each update here uses 128 completions.
- Qwen2.5 models may have seen GSM8K during pretraining. This repository cannot check that.
- Lenient accuracy checks only the final number, not the reasoning. Six known extractor
  failures are kept as expected-failure tests.
- TRL 0.18.2 applies no correction for the vLLM-trainer mismatch, and fixes vLLM's sampling
  seed at 0, so a different training seed changes the data order but not vLLM's random stream.
- Validation accuracy was still rising at update 350; longer training was not tried.
- The hacking test's intervals treat neighbouring updates as independent, so they are too
  narrow. The flag itself compares the correctness gain with half the total gain as point
  estimates, with no interval on that ratio, so a run near the boundary could flip on noise.
- The explanation for the 0.5B format failure, that a binary reward firing in 2 of 435 updates
  gives no within-group signal, is not tested. The obvious next experiment is a shaped format
  reward giving partial credit per tag, which should produce within-group variance where the
  binary reward does not.
- Two open questions are unresolved: the cause of the gradient spikes, and why TRL's logged KL
  and the end-of-run estimate agree at 0.5B (median 0.0094 against 0.0089) but not at 1.5B
  (0.0367 against 0.0129).
- No comparison with supervised fine-tuning or other RL algorithms.

## Reproducing

Each step is a Makefile target. Training times are from the committed training logs.

| Target | What it produces |
|---|---|
| `make download` | both pinned models and the pinned dataset (online) |
| `make test` | the unit tests, CPU only |
| `make smoke` | `results/runs/<UTC>_smoke/`: the stack end to end |
| `make baseline`, `make baseline-repeat`, `make compare-baseline-repeat` | 0.5B baseline and its repeat |
| `make format-probe`, `make format-probe-1.5b` | format and signal rates under sampling |
| `make trial`, `make logprob-check` | 10-update trial; log-prob and weight-sync check |
| `make train-0.5b` | main 0.5B run (5,761 s) |
| `make train-0.5b-seed1`, `make train-ablation`, `make train-ablation-seed1` | seed 1 (5,684 s) and the ablation (4,516 s, 4,852 s) |
| `make eval-0.5b`, `make eval-0.5b-repeat`, `make eval-ablation`, `make eval-ablation-repeat`, `make eval-seed1` | test evaluations |
| `make compare-0.5b`, `make compare-ablation`, `make compare-seed1`, `make val-curve-0.5b`, `make compare-0.5b-val` | paired comparisons and the validation curve |
| `make generations-0.5b`, `make generations-seed1`, `make kl-0.5b`, `make kl-seed1`, `make examples-0.5b` | degeneracy measures, KL from the base, fixed examples |
| `make baseline-1.5b`, `make baseline-1.5b-repeat`, `make compare-1.5b-baseline-repeat`, `make trial-1.5b`, `make train-1.5b` (5,930 s) | the 1.5B baseline, trial and run |
| `make eval-1.5b`, `make eval-1.5b-repeat`, `make compare-1.5b`, `make generations-1.5b`, `make kl-1.5b` | 1.5B evaluation and analyses |
| `make hacking-0.5b`, `make hacking-1.5b` | the hacking test and the reward figures |
| `make samples`, `make freeze`, `make summary` | committed completion samples, the environment, every README number |

## Layout

```
.
├── config/
│   ├── base.yaml            dataset and model versions, split, system prompt
│   ├── grpo.yaml            the GRPO recipe, every value explicit
│   ├── ablation_no_kl.yaml  beta 0, nothing else
│   ├── grpo_1.5b.yaml       the 1.5B model and its version, nothing else
│   └── seed1.yaml           training seed 1, nothing else
├── src/
│   ├── env_check.py         checks every pin in requirements.txt at run time
│   ├── data.py              GSM8K, the fixed split, prompts, configs, downloads
│   ├── extract.py           strict and lenient answer extraction
│   ├── reward.py            correctness, format and logged-only strict rewards
│   ├── evaluate.py          greedy evaluation, bootstrap intervals, adapter merging
│   ├── train_grpo.py        TRL GRPO with LoRA and vLLM colocate; the log-prob check
│   ├── smoke_test.py        the pinned stack end to end
│   └── analysis.py          probes, comparisons, degeneracy, KL, hacking test, samples, summary
├── tests/
│   ├── test_extract.py      including 6 known limitations kept as expected failures
│   ├── test_reward.py
│   ├── test_eval.py         split guard, data fingerprint, bootstrap, measures
│   └── test_hacking.py      the hacking test on synthetic curves with known answers
├── results/
│   ├── baseline.json, grpo_0.5b.json, ablation_no_kl.json, baseline_1.5b.json, grpo_1.5b.json
│   ├── figures/             reward components over training
│   ├── runs/                smoke tests, training logs, repeats, comparisons, probes, samples
│   └── environment.txt      the complete environment
├── notes/LOG.md             dated running log, failures included
├── Makefile
├── requirements.txt
└── LICENSE
```

`results/runs/examples_0.5b.json` holds the completions of three test problems chosen by seed
before anyone looked at them. `results/runs/*/completion_samples.json` hold training completions
chosen by a fixed rule; the full logs, about 55,680 completions per run, stay outside the
repository.

## Tests

`make test` runs 55 tests on CPU and expects 6 failures.

- `test_extract.py` covers strict and lenient extraction. Six known limitations are kept as
  expected failures: numbers in words, space-separated thousands, scientific notation,
  fractions, scale words, and lenient extraction taking a trailing number after the answer.
  Each asserts the correct answer, so the suite fails if one starts passing without the file
  being updated.
- `test_reward.py` covers the format rule and checks that correctness and format are
  independent: all four combinations occur.
- `test_eval.py` covers the split sizes, the absence of shared questions, the data fingerprint,
  the bootstrap (degenerate cases, agreement with the normal approximation, seeding), the paired
  bootstrap, scoring, and the degeneracy measures.
- `test_hacking.py` checks that the hacking test flags a format-driven rise and ignores a
  correctness-driven rise, flat curves, and a rise led by correctness.

## Log

`notes/LOG.md` is the dated record of the project: every decision with its reason, every run with
its duration, the failed install, the GPU sessions that were wasted, and each correction made
along the way.

## License

MIT. See [LICENSE](LICENSE).
