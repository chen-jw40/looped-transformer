# TRACE 完整数据集清单

## 下载与完整性

官方 TRACE README 指向的数据包已完整下载并解压：

```text
原始压缩包：data/downloads/TRACE_data.zip
解压目录：  data/TRACE/TRACE-Benchmark/
压缩包大小：约 77 MiB
解压后大小：约 258 MiB
SHA-256：   11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8
```

原完整性检查已检查每个标准任务都包含可解析的
`train.json`、`eval.json` 和 `test.json`，并验证每条记录都有字符串类型的
`prompt` 与 `answer`。完整性检查结果为 `complete: true`。

## 数据版本

数据包包含四种版本：

- `LLM-CL-Benchmark_500`
- `LLM-CL-Benchmark_1000`
- `LLM-CL-Benchmark_5000`
- `LLM-CL-Benchmark_Reasoning`

当前普通共享 LoRA 主实验固定使用 `LLM-CL-Benchmark_5000`。不同版本不会混合。

## 八个标准持续学习任务

| 任务 | 类型 | train | eval | test | 遗忘主指标 |
| --- | --- | ---: | ---: | ---: | --- |
| FOMC | 英文货币政策立场分类 | 5,000 | 496 | 496 | accuracy |
| ScienceQA | 科学选择题与解释生成 | 5,000 | 2,000 | 2,000 | answer accuracy |
| NumGLUE-cm | 数学推理 | 5,000 | 41 | 81 | accuracy |
| NumGLUE-ds | 数学/符号推理 | 5,000 | 164 | 325 | accuracy |
| C-STANCE | 中文立场分类 | 5,000 | 2,000 | 2,000 | accuracy |
| MeetingBank | 会议摘要 | 5,000 | 687 | 692 | ROUGE-L |
| Py150 | Python 代码补全 | 5,000 | 2,000 | 2,000 | fuzzy similarity |
| 20Minuten | 德文文本简化 | 5,000 | 200 | 200 | ROUGE-L（同时报告 SARI） |

此外还包含 Lima：train=1,030、eval=300、test=300。Lima 在 TRACE 中用于回放，
不作为第九个标准持续学习评测任务加入当前无回放 baseline。

## 当前任务顺序

全任务遗忘实验采用：

```text
FOMC → ScienceQA → NumGLUE-cm → NumGLUE-ds
→ C-STANCE → MeetingBank → Py150 → 20Minuten
```

这保留了当前四任务研究顺序，再加入 TRACE 的其余四个标准任务。

## 如何计算遗忘

训练脚本在初始状态及每学完一个任务后保存 checkpoint，并对任务进行回测。
`summary.json` 新增两个部分：

- `performance_matrix`：检查点 × 任务的主指标矩阵；
- `forgetting`：每个任务学完时、后续最好值、最终值以及遗忘量。
- `continual_aggregates`：归一化后的 checkpoint 宏平均、最终宏平均、BWT 和平均遗忘。

Py150 的 fuzzy similarity 原生范围为 0--100；只在持续学习汇总时除以 100，
原始任务指标保持不变。20Minuten 的 SARI 使用 13a tokenization，并与
BLEU-1、BLEU-4、ROUGE-L 一起保存。

主要遗忘定义为：

```text
final_forgetting_from_best
  = 学会该任务后出现过的最佳分数 - 全序列训练后的最终分数
```

所有主指标都是越高越好，所以正值表示遗忘，0 表示没有下降，负迁移或后续促进可从
完整性能矩阵中判断。

## 长输入协议

完整数据中 MeetingBank 和 Py150 有远超 4K 的输入，最长约 81K 和 88K token。
全任务作业显式使用 `max_length=4096`：

- 所有答案完整保留，绝不截断答案；
- MeetingBank 和其他长文本保留 prompt 开头；
- Py150 保留代码 prompt 末尾，以保留距离补全位置最近的上下文；
- 每个任务的超长数量与截断方向写入 `summary.json`。

这是一项明确的实验协议，不等同于原始全文评估，正式报告必须披露。

## 作业入口

先运行小规模八任务遗忘 pilot：

```bash
python3 scripts/experiment.py train --method lora --output-dir runs/trace_pilot --train-limit 200 --eval-limit 100
```

该 pilot 每任务固定抽取 200 条训练数据、100 条评估数据，用于验证完整闭环。

完整 5,000 条/任务版本：

```bash
qsub -v METHOD=lora,RUN_DIR=runs/trace_all_tasks_full pbs/train.pbs
```

完整版本计算量很大，只有在 FOMC 单任务、两任务和八任务 pilot 依次通过后才应提交。
