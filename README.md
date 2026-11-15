# Ouro 持续学习

使用 Ouro-1.4B 运行 TRACE 八任务和 CL15 十五任务。统一入口为
`scripts/experiment.py`；训练、完整 test 评估和中断恢复共用同一套实现。

保留 Joint、Local、Full、LoRA、O-LoRA、EWC、OSFT、GPM、Adam-NSCL，
以及所有任务同时可见的混合训练参考。实验专用启动器、smoke 和探索分支已移除。

## 环境与数据

需要 Python 3.10+、Apptainer、支持 BF16 的 CUDA GPU。当前容器为 ARM64：

- `containers/nvidia-pytorch-25.01-py3.sif`：训练；SHA256 见 `containers/SHA256SUMS`。
- `containers/nvidia-vllm-26.02-py3.sif`：评估，包含原生 Ouro 支持。

容器文件、模型和数据不纳入 Git。先准备上述容器，再从项目根目录执行：

```bash
python3 scripts/experiment.py setup cpu
python3 scripts/experiment.py setup assets
python3 scripts/experiment.py setup data
python3 scripts/experiment.py setup gpu
```

`assets` 下载固定版本 Ouro-1.4B、TRACE 和 O-LoRA 源数据，并应用本项目保留的
Transformers 4.55 cache 兼容修复；`data` 准备 TRACE；`gpu` 建立训练环境和评估指标依赖。
训练权重保持 FP32，前向/反向采用 BF16 autocast，关闭 TF32，使用 gradient checkpointing。

CL15 使用 O-LoRA 发布数据、Order 4。首次运行前转换一次：

```bash
python3 scripts/experiment.py prepare-cl15
```

默认从 `external/O-LoRA/CL_Benchmark/` 读取，输出到 `runs/cl15_data/data/`。
可用 `--source` 和 `--output-dir` 修改路径，训练时相应传入 `--data-root`。
保留原始任务指令、标签与来源哈希，排除 MNLI dev/test 的无标签 `-` 记录。
发布数据的 dev/test 相同，因此默认关闭早停，评估集不参与模型选择。

## 直接运行

默认包含全部训练阶段和各阶段所有已学任务的完整 test，不需要实验目录模板、
冻结脚本或预先执行 smoke。每次训练使用新的输出目录：

```bash
python3 scripts/experiment.py train --benchmark trace --algorithm joint --output-dir runs/trace_joint_seed42
python3 scripts/experiment.py train --benchmark trace --algorithm local --output-dir runs/trace_local_seed42
python3 scripts/experiment.py train --benchmark cl15 --algorithm joint --output-dir runs/cl15_joint_seed42
python3 scripts/experiment.py train --benchmark cl15 --algorithm local --output-dir runs/cl15_local_seed42
```

将 `--algorithm` 替换为下表名称即可运行 baseline：

| 名称 | 实现 |
|---|---|
| `joint` | 全深度历史谱；候选方向的收益计算覆盖全部深度；AdamW 后施加权重约束 |
| `local` | 同样的全局候选选择和正交化；收益仅来自候选的来源深度 |
| `full` | 无约束全参数顺序微调 |
| `lora` | q/v 上同一套 rank8 adapter，跨任务连续更新 |
| `olora` | 每任务新增 rank8 q/v adapter，冻结历史 adapter，输入侧重叠惩罚 |
| `ewc` | 多任务对角 empirical Fisher；默认 λ=400、每任务64条训练样本 |
| `osft` | 每任务权重 SVD，保护比例 `(stage-1)/任务数` |
| `gpm` | 合并各 loop 激活，追加式历史基，AdamW 前投影梯度 |
| `nscl` | FP64 历史协方差，投影 Adam 候选更新，默认沿用 AdamW decay |
| `mixed` | 全任务训练数据混合、匹配样本曝光量，仅评估最终模型 |

示例：

```bash
python3 scripts/experiment.py train --benchmark cl15 --algorithm gpm --gpm-max-rank 128 --output-dir runs/cl15_gpm128_seed42
python3 scripts/experiment.py train --benchmark trace --algorithm nscl --nscl-protection-rank 128 --output-dir runs/trace_nscl128_seed42
python3 scripts/experiment.py train --benchmark trace --algorithm olora --seed 43 --output-dir runs/trace_olora_seed43
```

GPM 不传 `--gpm-max-rank` 时使用 energy95，保护 rank 可增长。
NSCL 不传 `--nscl-protection-rank` 时使用原始谱阈值；`--nscl-decay-mode coupled`
切换到发布实现的 Adam L2 decay。固定 rank 是预算适配，不能与原始不限 rank 版本混同。

Joint/Local 默认 `--basis-max-rank 128 --history-rank 128`，校准64条训练样本，
每次采样16个 token，每模块每深度最多1024个向量。改变保护 rank 时显式设置：

```bash
python3 scripts/experiment.py train --benchmark trace --algorithm joint --basis-max-rank 32 --history-rank 128 --output-dir runs/trace_joint32_seed42
```

`--method` 保留底层兼容接口：`projected + --basis-strategy joint_greedy/joint_local`
对应 Joint/Local；旧 `--method joint` 对应混合训练。新命令统一使用 `--algorithm`。

## 默认训练协议

公共设置：Ouro-1.4B、K=4、lr=1e-5、micro batch=8、gradient accumulation=16，
有效 batch=128；关闭 early stopping；任务之间重置 optimizer。

| 设置 | TRACE | CL15 |
|---|---|---|
| 训练样本 | 每任务最多5000条 | 完整发布训练集，共55,650条 |
| epoch | 3/3/5/5/5/7/5/7 | 每任务2 |
| max length | 4096 | 512 |
| weight decay | 0 | 0.01 |
| 最终 test 样本 | 7,794 | 70,730 |
| 顺序训练阶段 test 项数 | 36 | 120 |
| 生成上限 | 按任务设置 | 16 tokens |

TRACE 顺序：FOMC → ScienceQA → NumGLUE-cm → NumGLUE-ds → C-STANCE → MeetingBank → Py150 → 20Minuten。
CL15 顺序：MNLI → CB → WiC → COPA → QQP → BoolQA → RTE → IMDB → yelp → amazon → SST-2 → dbpedia → agnews → MultiRC → yahoo。

`--epochs`、`--epochs-by-task TASK=N` 可覆盖 epoch；`--train-limit all` 使用完整训练集。
改变这些设置会形成不同实验协议。所有选项可通过 `train --help` 查看；预览不会启动容器或创建目录：

```bash
python3 scripts/experiment.py train --benchmark cl15 --algorithm local --output-dir runs/preview --dry-run
```

## PBS

只保留通用训练、评估两个 PBS。修改文件顶部队列、项目组、节点和 walltime 以适配集群：

```bash
qsub -v ALGORITHM=joint,BENCHMARK=trace,SEED=42,RUN_DIR=runs/trace_joint_seed42 pbs/train.pbs
qsub -v ALGORITHM=local,BENCHMARK=cl15,SEED=42,RUN_DIR=runs/cl15_local_seed42 pbs/train.pbs
qsub -v ALGORITHM=gpm,BENCHMARK=cl15,GPM_RANK=128,RUN_DIR=runs/cl15_gpm128_seed42 pbs/train.pbs
qsub -v ALGORITHM=nscl,BENCHMARK=trace,NSCL_RANK=128,RUN_DIR=runs/trace_nscl128_seed42 pbs/train.pbs
```

`RANK` 和 `HISTORY_RANK` 分别设置 Joint/Local 保护和历史 rank。其他参数在
`pbs/train.pbs` 的 `CONFIG` 修改。seed42–46 分别使用独立目录提交即可，无专用五 seed 启动器。
登录节点预览：

```bash
PBS_DRY_RUN=1 ALGORITHM=joint BENCHMARK=cl15 RUN_DIR=runs/preview bash pbs/train.pbs
```

## 续跑与评估

PBS 默认开启 optimizer 恢复；直接 CLI 使用 `OURO_RECOVERY_ENABLED=1` 开启。
恢复状态包含模型、optimizer、RNG、数据顺序和方法状态。使用相同命令与目录，加 `--resume`：

```bash
OURO_RECOVERY_ENABLED=1 python3 scripts/experiment.py train --benchmark trace --algorithm joint --output-dir runs/trace_joint_seed42 --resume
qsub -v ALGORITHM=joint,BENCHMARK=trace,RUN_DIR=runs/trace_joint_seed42,RESUME=1 pbs/train.pbs
```

配置和数据来源必须一致。恢复不会自动提交作业。
训练默认接续完整评估；`--train-only` 可将两步分开：

```bash
python3 scripts/experiment.py evaluate --run-dir runs/trace_joint_seed42
qsub -v RUN_DIR=runs/trace_joint_seed42 pbs/evaluate.pbs
```

评估可从已保存预测继续。改变 split 或生成参数时必须使用独立 `--output-dir`。
全部规定的 test 完成后，自动只保留最终模型和最终方法状态，保留预测、指标、日志、配置和清理清单；
未完成评估的权重和有效恢复断点保留。历史阶段权重清理后，已有阶段指标仍可用于 BWT。

## 输出与验证

每个 run 的 `summary.json` 包含配置、训练状态、阶段 test、得分矩阵、遗忘和来源哈希；
`predictions/` 保存原始预测。accuracy/ROUGE 乘100后与 similarity/SARI 计算任务宏平均。
汇总任意已完成运行：

```bash
python3 scripts/experiment.py summarize --runs runs/trace_joint_seed42 runs/trace_joint_seed43 --output-dir reports/joint_summary
```

输出 `statistics.json` 和 `scores.csv`，保留逐 seed 来源、配置、样本数及完成状态，
使用样本标准差 `ddof=1`。不同算法、rank、训练协议或数据哈希分组统计；未完成的 test 拒绝汇总。
混合训练是全任务可见的参考，不能视为持续学习算法或数学上界。

```bash
.venv-ouro/bin/python -m pytest -q tests
```

测试保留算法数值约束、基构建、真实小型 Ouro 的多任务训练与恢复、评估和 checkpoint 清理。
真实 Ouro 集成测试需要已下载的模型源码；缺失时会明确跳过。

项目代码位于 `ouro_pipeline/`，通用命令支持位于 `scripts/`，集群模板位于 `pbs/`。
`runs/`、`reports/`、模型和数据均不纳入 Git。`result/` 的写入需用户明确授权，规则见 `AGENTS.md`。
