# Looped Transformer 持续学习实验

从项目根目录运行。Ouro 使用 TRACE 八任务或 CL15 十五任务。Dory 使用 SuperNI 五任务，Huginn 使用 SuperNI 十五任务。每个命令运行一个方法、一个 seed。顺序方法在每个阶段评估所有已学任务，联合训练参考只评估最终模型。

## Ouro 环境与数据

Linux、Python 3.10+、支持 BF16 的 NVIDIA GPU。训练用 FP32 权重和 AdamW 状态、BF16 前向和反传。Ouro 训练与 vLLM 评估分别使用自己的 Python 环境。可用 Apptainer 复现原环境，镜像选用目标机器的 CPU 架构。

```bash
mkdir -p containers
apptainer pull containers/nvidia-pytorch-25.01-py3.sif docker://nvcr.io/nvidia/pytorch:25.01-py3
apptainer pull containers/nvidia-vllm-26.02-py3.sif docker://nvcr.io/nvidia/vllm:26.02-py3
python3 scripts/experiment.py setup cpu
python3 scripts/experiment.py setup assets
python3 scripts/experiment.py setup data
python3 scripts/experiment.py prepare-cl15
python3 scripts/experiment.py setup gpu
```

`setup assets` 下载固定版本的 Ouro、TRACE 和 O-LoRA，并应用 Ouro 的 Transformers cache 兼容修复。`setup data` 下载 TRACE 发布数据，`prepare-cl15` 转换 O-LoRA 数据。迁移已有输入时，可直接复制已修复的 `models/Ouro-1.4B/`、`data/TRACE/` 和 `runs/cl15_data/data/` 到相同的相对位置。

使用已有 CUDA Python 环境时，训练环境安装与驱动匹配的 PyTorch 和 `pip install -r requirements-ouro.txt`。评估环境使用支持原生 `OuroForCausalLM` 的 vLLM，参考镜像中的版本为 `0.15.1+befbc472`，另需 `nltk==3.9.1 rouge==1.0.1 fuzzywuzzy==0.18.0 sacrebleu==2.5.1`。指定两个解释器后，入口会直接启动对应进程。

```bash
export OURO_TRAIN_PYTHON=/absolute/path/to/training/bin/python
export OURO_VLLM_PYTHON=/absolute/path/to/vllm/bin/python
```

## Ouro 训练、评估与恢复

```bash
python3 scripts/experiment.py train --benchmark cl15 --algorithm cdjsp-svd \
  --basis-max-rank 128 --history-rank 128 --seed 42 --output-dir runs/cl15_svd_42
```

| 方法 | 训练参数 |
|---|---|
| CDJSP-SVD | `--algorithm cdjsp-svd` |
| CDJSP-Greedy、Local、跨深度重叠选基 | `--algorithm joint`、`local`、`overlap` |
| 可更新的 First、Last | `--algorithm joint --basis-depth-mode first` 或 `last` |
| 旧追加式 First、Last、全深度 | `--method projected --basis-strategy append --basis-depth-mode first`、`last` 或 `all` |
| 秩匹配的随机正交保护基 | `--method projected --basis-strategy random_orthogonal` |
| SeqFT（顺序全参数微调）、LoRA、O-LoRA、EWC、OSFT、GORP、ELLA | `--algorithm full`、`lora`、`olora`、`ewc`、`osft`、`gorp`、`ella` |
| GPM、Adam-NSCL | `--algorithm gpm`、`--algorithm nscl`，固定秩对照分别加 `--gpm-max-rank 128`、`--nscl-protection-rank 128` |
| MTL（离线联合训练参考） | `--algorithm mixed` |

CDJSP-SVD 沿用每个深度的任务等权、全迹归一化历史。对每个物理线性层拼接因子 `U_k sqrt(Λ_k / (K τ_k))`，在 FP64 中对因子 Gram 矩阵做特征分解，保留最大的、平方奇异值严格大于 `1e-12` 的至多 R 个方向，再以 FP32 QR 正交化。`--basis-svd-method` 控制每个深度的历史压缩。共享选基对已经压缩的因子求精确解。每层记录实际覆盖率、谱最优覆盖率和剩余尾能量。

`--benchmark trace` 切换到 TRACE。CL15 默认 Order 4。Order 5 和 Order 6 可在同一训练命令上分别追加下列任务顺序。

```text
--tasks MultiRC BoolQA WiC MNLI CB COPA QQP RTE IMDB SST-2 dbpedia agnews yelp amazon yahoo
--tasks yelp amazon MNLI CB COPA QQP RTE IMDB SST-2 dbpedia agnews yahoo MultiRC BoolQA WiC
```

`--dry-run` 显示解析后的配置。`--train-only` 单独训练，之后用 `python3 scripts/experiment.py evaluate --run-dir runs/cl15_svd_42` 评估。要保存优化器恢复状态，在训练前设置 `OURO_RECOVERY_ENABLED=1`，然后用原配置、原输出目录及 `--resume` 接续。使用 `runs/` 下的独立输出目录以支持完整测试后的权重保留。预测位于 `predictions/`，得分及训练配置位于 `summary.json`。

## Dory 与 Huginn 的 SuperNI 实验

两者都使用 SAPT 发布的 SuperNI 划分。数据准备和训练使用同一模型的分词器。Huginn 使用上述训练依赖、本地 Huginn-0125 模型和 8 次完整循环。Dory 使用独立的 CUDA PyTorch 环境、Transformers 5.24.1、NLTK、absl-py 和 six，运行 4 次完整循环。原实验使用的模型版本如下。

| 模型仓库 | revision |
|---|---|
| `tomg-group-umd/huginn-0125` | `bb6621b65e90b6a4b9b29ef88dc83866d450470c` |
| `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` | `ee517dd388a9b348890ae1e00dacc5eb4d0c750d` |

在 Dory 专用虚拟环境里安装 `pip install transformers==5.24.1 accelerate nltk==3.9.1 absl-py six`。下列一次性修复将固定版本 Dory 的 L2Norm 标量属性统一为 `eps`，用于复现训练环境。脚本先校验原文件或已修复文件的哈希。

```python
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

path = Path(find_spec("transformers.models.dory.modeling_dory").origin)
original = path.read_bytes()
updated = original.replace(b"self.variance_epsilon", b"self.eps")
assert sha256(original).hexdigest() in {
    "4b17084639cb15565468691ee1ae0b6ee9720bf89fe39e904e0e04d4e4679c34",
    "c1662e0403db8ed3df38b28c66ae49a8e8fd241f8925f119bc3b26eff6a9cb0a",
}
assert sha256(updated).hexdigest() == "c1662e0403db8ed3df38b28c66ae49a8e8fd241f8925f119bc3b26eff6a9cb0a"
if updated != original:
    path.write_bytes(updated)
```

以下示例在 Dory 环境中准备五任务数据并运行 CDJSP-SVD。Huginn 在自己的环境中将 `--family` 设为 `huginn`，并替换模型路径及输入、输出目录。

```bash
git clone https://github.com/circle-hit/SAPT.git external/SAPT
git -C external/SAPT checkout --detach 52a52b920324c656bdb6dac08e43dc600ba22f21
hf download nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --revision ee517dd388a9b348890ae1e00dacc5eb4d0c750d --local-dir models/Dory
python -m scripts.superni prepare --family dory --model models/Dory \
  --source external/SAPT/CL_Benchmark/SuperNI --output-dir data/dory-superni5
python -m scripts.superni train --inputs data/dory-superni5 --model models/Dory \
  --method cdjsp-svd --seed 42 --output-dir runs/dory_svd_42
```

Dory 与 Huginn 均支持 `seqft`、`joint`（贪心）、`cdjsp-svd`、`local`、`random`、`first`、`last`、`gpm`、`nscl`、`lora`。Dory 另支持 `mtl`，Huginn 另支持 `ewc`、`osft`、`olora`、`gorp`、`ella`。SuperNI 上的 First 和 Last 使用其原始追加式协议。完整准备目录可整体迁移，在新机器用 `--inputs` 指向该目录并指定相应模型。已开始的 SuperNI run 校验原始配置，恢复时需维持路径一致，再执行同一条训练命令。
