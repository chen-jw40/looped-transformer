# Ouro continual-learning evaluation pipeline

This repository implements the baseline in gated stages: model acceptance, data
acceptance, shared-LoRA smoke test, FOMC overfit, and FOMC → ScienceQA continual
learning. It also includes LoRA and full-weight historical projection runs.

The complete official TRACE archive is available under
`data/TRACE/TRACE-Benchmark/`. See `reports/TRACE完整数据集清单.md` for all eight
continual-learning tasks, the Lima replay set, split sizes, long-input policy,
and forgetting metrics.

## Pinned inputs

- Model: `ByteDance/Ouro-1.4B` at `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`
- TRACE: `462e39f616134f4f819efeb3baea8638c03c7db4`
- Data protocol: `LLM-CL-Benchmark_5000`
- GPU image: NVIDIA PyTorch `25.01-py3`, SHA-256 recorded in `containers/SHA256SUMS`
- Runtime: Python 3.12, CUDA 12.8, PyTorch 2.6.0a0, Transformers 4.55.0, PEFT 0.17.1

Downloaded artifact hashes are recorded in `ARTIFACTS.sha256`. A static scan of
the two trusted remote-code files found no process execution, network access, or
runtime `eval`/`exec` calls.

The pinned Ouro source used the pre-4.55 writable `Cache.key_cache` API. The
local `modeling_ouro.py` contains a minimal compatibility patch that maps each
physical-layer/UT-step cache slot to a Transformers 4.55 `DynamicLayer`. Model
weights are unchanged; `scripts/validate_ouro.py` tests the patched cache against
the no-cache logits.

Miyabi-G is ARM64. The public `torch==2.6.0` ARM64 wheel is CPU-only, so the
formal jobs use the pinned NVIDIA container. `.venv-ouro` is only for data
preparation and CPU tests; `.venv-ouro-gpu` inherits CUDA PyTorch from the image.

## Reproduce setup

```bash
bash scripts/setup_env.sh
bash scripts/fetch_assets.sh
bash scripts/fetch_trace_data.sh
bash scripts/setup_gpu_env.sh
```

Validate all four datasets and inspect overlength counts:

```bash
PYTHONPATH=. .venv-ouro/bin/python scripts/validate_data.py \
  --data-root data/TRACE/TRACE-Benchmark/LLM-CL-Benchmark_5000
```

ScienceQA contains six training examples longer than 1024 tokens (maximum 1073),
so formal jobs use a sequence limit of 1152 and never truncate answers.

## Gated execution

Run each command only after the preceding job passes:

```bash
qsub pbs/01_validate_ouro.pbs
qsub pbs/02_fomc_overfit.pbs
qsub pbs/03_fomc_pilot.pbs
qsub pbs/04_fomc_scienceqa.pbs
qsub pbs/05_trace_all_tasks_forgetting_pilot.pbs
qsub pbs/06_trace_all_tasks_full.pbs
```

The first job checks K=1/2/4 execution counts, parameter sharing, cache/no-cache
logits, shared trajectories, generation, final-exit loss, LoRA gradients, and one
optimizer update. The 32-example job evaluates the exact same deterministic
training subset before and after fitting. The training jobs use one adapter throughout, with one physical
`self_attn.o_proj` adapter per layer and no replay or projection.

## Depth-aware projected LoRA

`scripts/run_shared_lora_grouped_depth.py` keeps one fixed-budget PEFT LoRA and
uses all recurrent gradients at fixed K=4. In `task-depth` mode each task
contributes activation history only at its assigned `--route-depths` entry
(these are basis sampling depths, not gradient gates). `all-depths` collects
all four steps; `none` is the unprotected control.
The historical union uses rank-revealing SVD. After AdamW, actual A and B
updates are constrained against task-entry factors so BA U stays constant
within the recorded numerical tolerance. Full-rank A0 U can freeze B;
constraint ranks and errors are recorded per task. This local linear
invariant does not guarantee constant outputs of the entire recurrent model.
Stage one has no constraint and follows ordinary SFT exactly.
Superseded routing code/results are recoverable in
`archive/superseded_depth_route_20260921/`.

The first full-data ordinary baseline uses the shortest-sequence TRACE task,
NumGLUE-ds (5000 train / 164 validation / 325 held-out test):

```bash
qsub pbs/10_numglue_ds_full_baseline.pbs
```

It trains the original continuously shared LoRA without projection or replay.
The validation split is used during development; the test split remains held
out until the protocol is frozen.

The projected run records per-layer retained ranks, residuals, saturation,
basis storage, merge consistency, the performance matrix, and forgetting in
its `summary.json`. Validate the mathematical helpers before submission:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

Each continual-learning pipeline writes one checkpoint per completed task,
`summary.json`, and raw JSONL predictions. For a two-task LoRA run, the
checkpoints are `01_after_FOMC` and `02_after_ScienceQA`.
FOMC uses strict string equality. ScienceQA uses the first
character for answer accuracy and also reports the TRACE BLEU/ROUGE reasoning
metrics. Validation data is the default; use `--eval-split test` only for a fixed
final report after hyperparameters are frozen.

TRACE evaluation runs in vLLM after training has released the GPU. The PBS jobs
use `scripts/train_and_eval_vllm.sh` to run both phases; training Python entry
points alone save checkpoints and leave evaluation pending. Existing runs can
be evaluated with `python3 scripts/run_vllm_evaluations.py --run-dir RUN_DIR`
from a GPU host shell. Each vLLM worker loads one checkpoint at one recurrent
depth and exits before the next worker starts. On approximately 96 GiB of free
GPU memory, the automatic request batch is 64 with at most 85% device memory
assigned to vLLM. The worker reads actual free memory at startup and chooses
smaller batches on less available memory; vLLM may schedule fewer than 64
requests concurrently when their contexts are long. `--batch-size` and
`--gpu-memory-utilization` override those limits on the evaluation command.

## Full fine-tuning controls

The two full-weight entry points use the same task order, answer-only final-exit
loss, FP32 trainable parameters and AdamW states, BF16 autocast, gradient
checkpointing, and checkpoint/evaluation protocol. They require one CUDA GPU
with BF16 support. Unlike adapter checkpoints, each stage saves a full FP32
model; Ouro-1.4B needs roughly 5.6 GB of checkpoint storage per stage.
Run these commands inside a GPU allocation:

```bash
bash scripts/train_and_eval_vllm.sh full \
  --output-dir runs/full_unconstrained --eval-limit 128

bash scripts/train_and_eval_vllm.sh projected \
  --output-dir runs/full_task_depth --eval-limit 128
```

Both commands train the same eight TRACE tasks with K=4, 5000 training samples
per task, gradient accumulation 16, and vLLM validation evaluation. The second
command samples historical input activations separately at route depths
`0 0 1 1 2 2 3 3`. At each new task, it protects the union of bases collected
at every earlier task's selected depth. This matters because all recurrent
passes share the same physical weights. The basis rank limit applies
separately at each depth, so the union across depths can be larger; the
actual union rank is logged per layer.
Here `--loops=4` sets `total_ut_steps=4`, so the local Ouro implementation
physically runs all four passes. Training and generation explicitly select the
last output with `exit_at_step=3`; `early_exit_threshold` has no effect on
these runs. The route depths are zero-based sampling steps, not early exits.
After each AdamW step, each protected linear weight is corrected to satisfy
`W U = W_task_entry U`; a protected linear bias is kept at its task-entry value.
The first task has no constraint. `--route-depths` can override the schedule;
`--projection-scope o-proj` restricts the protection to the same physical
projection modules used by the LoRA experiments. The default `all-linear`
also covers attention, MLP, output head, and exit-gate linear weights.

All model parameters remain trainable in both runs. Embeddings and norm weights
have no activation-subspace correction, so the local `W U` invariant is not a
global old-task output guarantee. The projected run saves basis checkpoints and
per-stage constraint ranks/errors plus a list of unprojected trainable
parameters in `summary.json`. Use the same evaluation settings for both runs
when comparing them. Full checkpoints include the Ouro remote-code files so
vLLM can load each checkpoint directly.

## Training GPU memory in W&B

The shared LoRA, grouped-depth LoRA, and both full-weight training entry points
log GPU memory at every optimizer step when W&B is enabled. The
`train/gpu/allocated_gib` and `train/gpu/reserved_gib` metrics are current
PyTorch allocations. `train/gpu/peak_allocated_gib` and
`train/gpu/peak_reserved_gib` are peaks since the previous optimizer step.
`train/gpu/peak_reserved_pct` compares that peak with device capacity.
`train/gpu/device_used_gib`, `train/gpu/device_total_gib`, and
`train/gpu/device_used_pct` describe the whole GPU, including other processes.
Use `--wandb-mode online` with a `WANDB_API_KEY` to upload metrics, or
`--wandb-mode offline` to save them locally. Jobs explicitly set to
`--wandb-mode disabled` do not create W&B logs.

For both full-weight runs, each checkpoint evaluated by vLLM also uploads
`eval/performance_matrix` as a W&B table containing every evaluated
checkpoint and previously seen task. The current row is logged as scalar
`eval/<metric>/<task>` values, with `eval/stage` and
`eval/macro_average_available_tasks`. The complete matrix is also kept in
the W&B run summary and local `summary.json`. TRACE uses accuracy for five
classification tasks, ROUGE-L for MeetingBank and 20Minuten, and similarity
for Py150. These evaluation logs arrive after the training phase, when the
standalone vLLM evaluator completes each checkpoint.
