# Ouro 八任务持续学习实验

项目只使用 PBS 和 Python。唯一可执行入口是 `scripts/experiment.py`，所有命令参数、默认值、任务顺序、生成长度和主指标集中在 `scripts/parameters.py`。核心训练、推理和投影实现位于 `ouro_pipeline/`，辅助代码位于 `scripts/`；PBS 只申请资源并调用统一入口。

## 训练方法

| `--method` | 方法 | 默认学习率 |
|---|---|---:|
| `full` | 无约束全参数微调 | 1e-5 |
| `projected` | 全参数 task-depth 历史激活投影 | 1e-5 |
| `lora` | 同一个共享 LoRA 连续训练 | 1e-4 |
| `grouped` | 按深度配置的共享 LoRA，可选历史投影 | 1e-4 |

默认任务顺序：FOMC → ScienceQA → NumGLUE-cm → NumGLUE-ds → C-STANCE → MeetingBank → Py150 → 20Minuten。默认每任务 5000 个训练样本、1 epoch、K=4、micro batch=1、gradient accumulation=16、max_length=4096。方法、任务、样本数和训练超参数均可从统一 CLI 覆盖。

默认训练时使用当前任务的 `eval.json` 做低频 early stopping：固定 seed=42 选择最多 128 个验证样本，按答案 token 的交叉熵选择权重。至少每 150 个 optimizer steps 检查一次，每任务最多 6 次，并包含最终更新；连续 2 次无至少 0.001 的改善时停止，恢复所选最佳权重，再进入下一个任务。5000 样本、1 epoch、accumulation=16 时最多在第 150、300、313 个更新检查，共 3 次。验证不做文本生成，不使用 test。`--epochs` 是每任务最大训练轮数，early stopping 不会额外增加轮数。`--no-early-stopping` 可关闭。

训练完成后默认仅在最终 checkpoint 上评估完整 `test.json` 的八个任务。`--checkpoint-scope all` 可评估全部阶段，以计算 BWT 和遗忘；仅测试最终 checkpoint 时无法估计这些指标。`--train-only` 只训练。

查看完整参数以及运行前的解析结果：

```bash
python3 scripts/experiment.py train --help
python3 scripts/experiment.py train --method projected --output-dir runs/new_projected --dry-run
python3 scripts/experiment.py evaluate --help
```

## PBS 作业

仅保留五个通用 PBS 文件：

| 文件 | 用途 | `qsub -v` 参数 |
|---|---|---|
| `pbs/train.pbs` | 四种方法训练，再测试 | `RUN_DIR`，可选 `METHOD`、`SEED` |
| `pbs/evaluate.pbs` | 已有 checkpoint 的独立评估 | `RUN_DIR`、`EVAL_DIR`，可选 `SPLIT`、`CHECKPOINT_SCOPE` |
| `pbs/test_seeds.pbs` | 已有直接微调 seed42–46 的最终 test | `TEST_SEED` |
| `pbs/base.pbs` | 未训练模型的八任务基线 | `RUN_DIR` |
| `pbs/validate.pbs` | GPU 和 Ouro 模型检查 | 无 |

从项目根目录提交；训练输出必须使用新的目录。

```bash
qsub -v METHOD=full,SEED=42,RUN_DIR=runs/new_full_seed42 pbs/train.pbs
qsub -v METHOD=projected,SEED=42,RUN_DIR=runs/new_projected_seed42 pbs/train.pbs
qsub -v METHOD=lora,SEED=42,RUN_DIR=runs/new_lora_seed42 pbs/train.pbs
qsub -v METHOD=grouped,SEED=42,RUN_DIR=runs/new_grouped_seed42 pbs/train.pbs

qsub -v RUN_DIR=runs/new_full_seed42,EVAL_DIR=runs/new_full_seed42_test,SPLIT=test pbs/evaluate.pbs
qsub -v TEST_SEED=42 pbs/test_seeds.pbs
```

PBS 中只有少量作业身份参数；修改其他超参数可直接在其 Python 调用中添加 CLI 参数，所有选项仍由同一个参数注册表定义。GPU 主机上也可直接使用 Python：

```bash
python3 scripts/experiment.py train --method full --output-dir runs/new_full --epochs 3
python3 scripts/experiment.py evaluate --run-dir runs/new_full --checkpoint-scope all
python3 scripts/experiment.py base --output-dir runs/base_k4
```

Python 自动启动固定的 PyTorch/vLLM Apptainer 容器。训练进程退出释放 GPU 后再启动 vLLM；每个 checkpoint/深度独立运行。没有独立 shell 启动脚本。

## 已有五次直接微调的 test

历史 source 路径登记在 `TEST_SOURCES`。只读取已训练的 `08_after_20Minuten`，不重新训练，不追溯执行 early stopping。每个 seed 只评估一次完整八任务 test，输出到 `runs/20261005_direct_finetune_k4_5seeds_test/seedXX/`。checkpoint 使用指向原权重的链接，不复制大模型。已有验证预测和汇总不会被替换。

```bash
python3 scripts/experiment.py test-seeds --seed 42 --prepare-only
python3 scripts/experiment.py test-seeds --seed 42 --dry-run
qsub -v TEST_SEED=43 pbs/test_seeds.pbs
qsub -v TEST_SEED=44 pbs/test_seeds.pbs
qsub -v TEST_SEED=45 pbs/test_seeds.pbs
qsub -v TEST_SEED=46 pbs/test_seeds.pbs
```

最后完成的 seed 自动汇总五次结果，生成 `test_scores.csv`、`statistics.json`、`summary.md`；也可手动执行 `python3 scripts/experiment.py summarize`。完成标记前会将每条实际预测的 prompt/reference/index 与 test.json 核对。

## 评估设置

完整 test、不抽样，temperature=0，默认 batch=64、GPU memory utilization=0.85。每个任务的生成上限在 `MAX_NEW_TOKENS` 中统一管理：FOMC/C-STANCE=8，ScienceQA/MeetingBank=1024，NumGLUE-cm/ds=32，Py150=256，20Minuten=512。

分类及数值任务使用 accuracy，MeetingBank 使用 ROUGE-L，Py150 使用 fuzzy similarity，20Minuten 使用 SARI，同时保留 BLEU/ROUGE 等辅助指标。宏平均先统一为 0–100 分，五次运行使用样本标准差（ddof=1）。历史汇总若没有声明 `primary_metrics`，其原有 ROUGE-L 主指标口径仍可读取。

输入保留最多 4095 个 prompt token 加 BOS。长文本保留开头，Py150 保留末尾；截断方向和数量记录在结果中。对历史运行改变评估 split 必须指定单独的 `--output-dir`，以免混合 eval/test 结果。

`result/` 是用户明确授权后才能写入的归档目录，规则见 `AGENTS.md`。所有自动输出默认位于 `runs/`。

## 投影与模型协议

全参数训练使用 FP32 参数和 AdamW 状态、BF16 autocast、gradient checkpointing。K=4 时物理运行四次共享层，并以最后一次输出计算答案 loss。全参数投影默认对所有 linear 的更新施加历史子空间约束，route depths 默认 `0 0 1 1 2 2 3 3`；`--projection-scope o-proj` 可只保护注意力输出投影。历史基由 rank-revealing SVD 合并，默认每深度最大 rank=128。

这些是局部 `W U`/LoRA 更新约束，不能保证整个模型的旧任务输出不变；embedding 和 norm 等未投影参数仍可改变。每个阶段保留投影诊断、basis 和 checkpoint。

## 环境与输入

- Ouro-1.4B revision：`574fa66cb8bf5abdc979642d01cf2b79b16bfab1`。
- TRACE revision：`462e39f616134f4f819efeb3baea8638c03c7db4`。
- 数据协议：`LLM-CL-Benchmark_5000`，数据位于 `data/TRACE/TRACE-Benchmark/`。
- PyTorch 容器：`containers/nvidia-pytorch-25.01-py3.sif`，哈希见 `containers/SHA256SUMS`。
- vLLM 容器：`containers/nvidia-vllm-26.02-py3.sif`。
- Miyabi-G 使用 ARM64；公共 ARM64 torch wheel 用于 CPU 检查，训练使用容器内 CUDA torch。

```bash
python3 scripts/experiment.py setup cpu
python3 scripts/experiment.py setup assets
python3 scripts/experiment.py setup data
python3 scripts/experiment.py setup gpu
python3 scripts/experiment.py validate --kind data
qsub pbs/validate.pbs
```

Ouro 本地 remote-code 已针对 Transformers 的 DynamicLayer cache 做过兼容补丁，模型权重不变。重新下载模型后仍需保留该兼容实现；模型检查覆盖循环执行数、cache/no-cache logits 和共享轨迹。

评分可从保存的预测重算，无需推理：

```bash
python3 scripts/experiment.py recompute runs/your_run
```

目录职责：`ouro_pipeline/` 保留模型、训练、推理评测、指标；`scripts/experiment.py` 是命令入口，`scripts/` 中其他模块负责统一参数配置、容器启动、环境准备、数据及模型检查、五次运行测试调度、报告和统计汇总。辅助模块由统一入口调用，不单独维护参数解析。
