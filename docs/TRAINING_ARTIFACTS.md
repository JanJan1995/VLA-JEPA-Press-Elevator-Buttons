# 训练产物说明：断点、推理权重与日志

更新：2026-10-12。

本文解释 VLA-JEPA 项目的训练输出文件，适用于理解产物、恢复训练、导出推理权重和检查日志。通用约定以当前项目实现为准；DeepSpeed 的文件结构还取决于版本、ZeRO 阶段和并行方式。文中的 `steps_3835` 是一次双卡 ZeRO-2 训练的示例，不是固定步数要求。

## 1. 先区分三类产物

| 类别 | 解决的问题 | 典型产物 |
| --- | --- | --- |
| 训练断点 | 中断后继续训练，恢复优化器、学习率、随机数和数据位置 | `checkpoints/steps_<N>/` |
| 推理权重 | 构建模型并进行前向预测，不恢复训练现场 | `checkpoints/steps_<N>_pytorch_model.pt` |
| 配置、日志与证据 | 确认如何训练、数据如何处理、结果如何、是否上传成功 | `config.yaml`、`dataset_statistics.json`、日志和报告 |

`N` 表示 optimizer update，即完成了多少次参数更新，不是样本数，也不是单个 microbatch 的计数。启用梯度累积（GA）后，通常累计多个 microbatch 才更新一次参数。

最后一个 checkpoint 表示最后保存的训练状态，不自动表示验证效果最好的模型。

## 2. 输出目录里有哪些文件

以下是结构示意。部分文件由训练配置控制，部分由启动脚本、W&B 转发器或额外验证生成，并非每次运行都会全部出现。

```text
<run_dir>/
├── config.yaml
├── config.json
├── dataset_statistics.json
├── dataset_split.json
├── temporal_sampling.json
├── sample_weighting_statistics.json
├── encoder_provenance.json
├── checkpoints/
│   ├── steps_<N>/                     # 完整训练断点
│   └── steps_<N>_pytorch_model.pt      # 可选：单独导出的推理参数
├── final_model/pytorch_model.pt       # 可选：结束时另存的模型参数
├── training.log
├── metrics.jsonl
├── summary.jsonl
├── training_progress.json
├── train_status.json
├── eval_step_<N>.json
├── subtask_metrics_step_<N>.json
├── cuda_memory_rank_<R>.json
├── wandb/
├── wandb_relay.json
└── wandb_relay.log
```

### 配置、数据和来源记录

| 文件 | 用途 |
| --- | --- |
| `config.yaml` | 该次运行保存的训练配置。当前推理加载器使用这个文件构建模型，不能随意换成另一次实验的配置 |
| `config.json` | 同次配置的 JSON 表示；当前推理入口实际读取 YAML |
| `dataset_statistics.json` | 数据归一化统计，供动作、状态的归一化及动作还原使用。必须与所用权重匹配 |
| `dataset_split.json` | 训练/验证划分记录，用于复核数据划分 |
| `temporal_sampling.json` | 视频、动作等时间采样约定的记录 |
| `sample_weighting_statistics.json` | SARM 样本权重相关统计，不是模型参数，也不是每一步 loss 曲线 |
| `encoder_provenance.json` | 预训练 encoder 来源及相关身份约束，供追溯和恢复校验使用 |
| `reviewed_*` | 某些启动脚本保存的已审核配置副本；属于启动流程产物，不是 DeepSpeed 标准文件 |

项目规范数据根目录为 `/data/scratch/chenzijian/datasets`，基础模型根目录为 `/data/scratch/chenzijian/models_zoo`。具体使用哪些子目录，应以该次运行的配置及数据记录为准。

## 3. 一个 DeepSpeed 训练断点内部是什么

以双卡、BF16、ZeRO-2 的 `steps_3835` 为例：

```text
steps_3835/
├── pytorch_model/
│   ├── mp_rank_00_model_states.pt
│   ├── bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt
│   └── bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt
├── latest
├── trainer_state.json
├── random_states_0.pkl
├── random_states_1.pkl
├── custom_checkpoint_0.pkl
├── encoder_provenance.json
└── zero_to_fp32.py
```

| 文件 | 内容及用途 |
| --- | --- |
| `mp_rank_00_model_states.pt` | DeepSpeed 的模型状态容器。示例中的 `module` 字段包含完整模型参数字典；此外还有 DeepSpeed 元信息。整个容器不能直接当作平铺的模型 `state_dict` 加载 |
| `*_optim_states.pt` | 各进程的优化器状态分片，包括 AdamW 的梯度移动平均、梯度平方移动平均、FP32 主参数等恢复训练所需信息 |
| `trainer_state.json` | 本项目记录的参数更新次数、训练语义版本、数据读取位置和优化器参数组约束 |
| `random_states_<R>.pkl` | Accelerate 保存的进程 R 的随机数生成器状态 |
| `custom_checkpoint_0.pkl` | Accelerate 保存的自定义注册对象；当前项目注册的是学习率调度器。编号由注册顺序决定，不是 GPU 编号 |
| `encoder_provenance.json` | 该断点的 encoder 来源及身份约束，用于恢复一致性检查 |
| `latest` | 该目录内的 DeepSpeed 保存标签。示例中内容为 `pytorch_model`，不是“整个训练最近的 step” |
| `zero_to_fp32.py` | 随断点保存的 FP32 权重恢复工具。具体参数可查看其 `--help`；恢复 FP32 参数需要相应优化器分片 |

### 文件名里的 rank 到底是什么

```text
bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt
```

| 名称部分 | 含义 |
| --- | --- |
| `bf16` | 启用了 BF16 训练模式；不意味着文件内所有 Tensor 都是 BF16 |
| `zero_pp_rank_1` | 当前安装版本的命名实现实际传入 ZeRO 数据并行组内的 rank；这个文件属于分片 1，不能仅凭 `pp` 就认定启用了流水线并行 |
| `mp_rank_00` | model-parallel rank，即模型并行编号 0；`00` 是补零显示，不表示物理 GPU 0 |
| `optim_states.pt` | 优化器状态文件 |

示例没有启用模型并行，两张 GPU 的数据并行 rank 分别为 0、1，模型并行 rank 都是 0。因此两个优化器文件都包含 `mp_rank_00` 是正常的。

rank 是进程在某个并行组内的编号。示例恰好使用物理 GPU 0、1；更换可见 GPU 后，rank 不一定等于物理 GPU 编号。

### 为什么是两个 Optimizer 状态文件

本项目采用一张 GPU 对应一个训练进程。每个进程有自己的 Optimizer 对象，ZeRO-2 自动划分它们负责维护的优化器状态和参数更新工作；不需要用户手动切分网络层。

用四个可训练参数示意：

```text
前向计算：GPU 0 和 GPU 1 都有完整模型 [θ1, θ2, θ3, θ4]
处理数据：两张 GPU 分别处理不同数据，各自产生梯度
梯度归约：GPU 0 得到汇总后的 [g1, g2]，GPU 1 得到 [g3, g4]
参数更新：GPU 0 更新 [θ1, θ2]，GPU 1 更新 [θ3, θ4]
参数收集：两张 GPU 都获得完整且一致的 [θ1′, θ2′, θ3′, θ4′]
```

每个汇总后的梯度都包含各数据并行进程的贡献。负责某一分片，不表示只用自己那张卡的数据更新。归约并分发梯度称为 Reduce-Scatter，收集更新后的参数分片称为 All-Gather；实际实现可以按通信桶在反向传播时进行归约，与计算重叠。

这种方式仍属于数据并行。主进程 rank 0 并不独自更新所有参数。普通 DDP 通常在各进程维护完整优化器状态；ZeRO-2 将这些状态分片，以减少显存占用。实际分片可能跨越参数 Tensor 边界，不一定对应完整网络层。

以上完整 BF16 参数的说明适用于这里核对过的 ZeRO-2 断点。ZeRO-3、模型并行或排除冻结参数的保存方式可能不同，不能直接套用其导出方法。

### `random_states_<R>.pkl` 不只是一个 seed

示例中两个文件均包含以下字段：

| 字段 | 内容 |
| --- | --- |
| `random_state` | Python `random` 的状态 |
| `numpy_random_seed` | NumPy 随机数生成器的完整状态 |
| `torch_manual_seed` | PyTorch CPU 随机数生成器的状态 |
| `torch_cuda_manual_seed` | 该进程中可见 CUDA 设备的随机数生成器状态列表 |
| `step` | Accelerate 的内部计步信息；项目恢复步数以 `trainer_state.json` 为准 |

seed 决定随机序列从哪里开始；RNG state 记录序列已经走到哪里。训练中的随机噪声、随机时间步等操作会推进序列，断点恢复时仅重新设置初始 seed 无法接续原来的位置。

每个文件对应一个进程，并非仅保存某一张物理 GPU 的一个随机状态。完整恢复还依赖数据位置、优化器和配置一致性；保存 RNG state 本身不保证跨环境、跨配置逐位复现。

## 4. 恢复训练与加载推理权重分别需要什么

| 目的 | 应使用的入口 | 需要保留什么 |
| --- | --- | --- |
| 精确续训 | 完整 `steps_<N>/` 目录 | 全部断点文件、对应配置、数据及其身份记录、基础模型资源和兼容代码环境 |
| 推理 | 平铺的模型参数 `.pt` 文件 | 权重、对应 `config.yaml`、`dataset_statistics.json`、配置引用的基础模型/tokenizer 和兼容代码环境 |
| 用已训练参数开始新实验 | 显式的权重初始化（warm-start） | 模型参数及匹配配置；这与恢复原优化器、原数据位置的续训不同 |

本项目续训配置入口示意：

```yaml
trainer:
  is_resume: true
  resume_from_checkpoint: /path/to/run/checkpoints/steps_1000
```

当前严格续训会校验训练语义、数据游标、优化器参数组及来源约束。不能默认改变 GPU 数、batch size、GA 或优化器设置后还能按原断点精确恢复；应先确认恢复约束。

### 推理权重怎样得到

当前保存配置中：

- `trainer.save_checkpoints` 控制是否保存训练断点。
- `trainer.save_interval` 控制按多少次参数更新保存一次；训练结束时也会补存尚未保存的最终步。
- `trainer.export_deployment_checkpoints` 控制保存断点时是否额外导出 `steps_<N>_pytorch_model.pt`。
- `trainer.save_final_model` 控制结束时是否额外写入 `final_model/pytorch_model.pt`。
- `trainer.save_total_limit` 控制保留的断点数量；`null` 表示不按数量轮换。该数量与保存间隔是两个不同设置。

没有单独的推理 `.pt`，不代表训练失败。对于已经确认 `module` 完整的 ZeRO-2 断点，可在训练完成后从模型状态容器提取：

```python
# 核心原理示意，source 和 target 需替换为实际路径。
checkpoint = torch.load(source, map_location="cpu", weights_only=True)
state_dict = checkpoint["module"]
torch.save(state_dict, target)
```

正式导出应使用新的输出文件，校验参数名称、形状、数值及版本标记，再使用项目加载器严格加载验证。示例的 BF16 导出不需要合并优化器分片；如果需要恢复 FP32 主参数，则需走相应的 FP32 恢复流程。ZeRO-3 等其他格式需按其规则聚合参数。

当前推荐的推理文件布局：

```text
<run_dir>/
├── config.yaml
├── dataset_statistics.json
└── checkpoints/
    └── steps_<N>_pytorch_model.pt
```

加载示意：

```python
from starVLA.model.framework.base_framework import baseframework
model = baseframework.from_pretrained(
    "/path/to/run/checkpoints/steps_1000_pytorch_model.pt"
)
```

当前加载器从权重路径的上两级目录读取配置和统计，要求权重字典严格匹配模型。不要直接传入 `steps_<N>/` 目录或 DeepSpeed 的嵌套状态容器。只把 `.pt` 单独复制到任意位置，自动加载可能缺少所需文件。`final_model/pytorch_model.pt` 具有同样的两级目录关系，但应核对其实际内容与配置。

模型给出的归一化动作还需要按对应统计量还原。严格加载成功和一次前向成功，只能证明相应接口及数值检查通过，不代表已经验证机器人闭环成功率。

项目约定：GPU 加载、推理或训练验证必须先通过 `ssh H200`，使用 `vla-jepa` 环境；不能在当前联网服务器直接进行 GPU 验证。

## 5. 日志、评估结果与 W&B

| 文件 | 用途 |
| --- | --- |
| `training.log` | 启动脚本重定向保存的终端输出，含训练信息、错误和诊断 |
| `metrics.jsonl` | 一行一条 JSON 指标记录；启用共享文件转发时，作为 W&B 上传的数据源 |
| `summary.jsonl` | 当前实现记录各次保存的 checkpoint 步数；不是完整训练指标历史 |
| `training_progress.json` | 训练进程写出的进度快照，不包含完整历史 |
| `train_status.json` | 启动管理脚本写出的生命周期状态，如开始、完成或失败；不属于 DeepSpeed 标准文件 |
| `eval_step_<N>.json` | 某次验证的汇总指标 |
| `subtask_metrics_step_<N>.json` | subtask 分类及时间序列相关指标 |
| `cuda_memory_rank_<R>.json` | 可选的各进程显存统计 |
| `wandb/` | W&B SDK 的本地运行文件，具体内容依在线、离线和转发方式而异 |
| `wandb_relay.json` | 项目转发器的状态、运行身份及读取进度等信息 |
| `wandb_relay.log` | 转发器日志，用于排查上传异常 |

在当前网络隔离方案中，H200 写共享目录中的 `metrics.jsonl`，联网服务器运行转发器上传。训练配置中的 `wandb_mode: disabled` 只说明训练进程不直接上传，不能据此判断转发器是否上传成功。

判断上传是否完整，需要核对远端 run、最终 step、本地与远端指标记录及转发进度；本地存在日志或 `wandb/` 目录并不等于已上传。六条指标序列上传完成，也不表示完整终端日志或模型权重已作为 W&B artifact 上传。

### Loss 中的两种“加权”

一类是 SARM 对不同样本赋予不同权重；另一类是给整个损失项乘系数。这两种概念应分开理解。

| 上传指标 | SARM 样本加权 | 损失项系数与含义 |
| --- | --- | --- |
| `action_loss` | 启用 sample weighting 时有 | 包含 flow loss 和开启时的加权旋转辅助项 |
| `wm_loss` | 无 | 已乘 `trainer.wm_loss_weight`，当前实现默认 0.1 |
| `subtask_loss` | 无 | 已乘 `framework.subtask.loss_weight` |
| `eval/action_loss_unweighted` | 无 | 不加 SARM 权重，但仍包含开启时的旋转项及其系数 |
| `eval/subtask_macro_f1` | 无 | 各类别 F1 等权平均，不是 loss；SARM 伪标签下反映标签一致性 |
| `learning_rate` | 不适用 | 当前记录的首个参数组学习率，不代表所有参数组均使用相同值 |

正常有效监督情况下，可将当前目标写为：

```text
action_loss  = Σ[wᵢ × (flow_lossᵢ + λrot × rotation_lossᵢ)] / Σwᵢ
wm_loss      = λwm × 有效目标上的平均世界模型损失
subtask_loss = λsub × 平均分类交叉熵
total_loss   = action_loss + wm_loss + subtask_loss
```

未启用的辅助项不计入；无效动作样本不参与动作项，分母及空监督情况由代码处理。关闭 SARM 样本加权后，有效动作样本等权。本项目三个主训练 loss 按整个分布式梯度累积窗口归一化汇总；其它本地诊断不能默认具有相同统计口径。

示例训练中 `λrot = λwm = λsub = 0.1`，且开启 SARM，所以训练 `action_loss` 经过样本加权，`wm_loss` 和 `subtask_loss` 没有 SARM 加权但已乘各自系数。不能直接把训练动作 loss 与 unweighted 验证动作 loss 的绝对大小作同口径比较。

更多图表解释见 [W&B 主要训练图表](TRAINING_METRICS.md)。

## 6. 用一次实际训练核对这些概念

以下仅作为文件格式和验证流程的示例，不是后续训练的默认配置。

示例运行目录：

```text
/data/scratch/chenzijian/vla_jepa_runs/piper_elevator_vjepa21_384_h2_state512_corrected_bs16_ga4_2ep_2gpu01_20261011
```

- 训练断点：`checkpoints/steps_3835/`，代表完成 3835 次参数更新后的训练状态。
- 两个优化器分片：对应两个数据并行进程，模型并行编号均为 0。
- 已导出的推理权重：`checkpoints/steps_3835_pytorch_model.pt`，约 5.17 GiB，共 1647 个 Tensor。
- 示例导出对比确认全部 Tensor 与源参数一致，浮点 Tensor 有限，corrected RoPE 标记匹配。
- 已保存的 H200 验证报告记录：公共加载器严格加载通过，真实样本输出动作 `[1,7,9]`、分类 logits `[1,3]`，数值有限。
- 已保存的上传核验记录：本地和远端均为 386 条记录，上传至 step 3835，远端状态为 `finished`。

该例额外产生了以下报告；这些是本项目的补充验证文件，不是 DeepSpeed 或 W&B 自动统一生成的标准文件：

| 文件 | 证明什么 |
| --- | --- |
| `final_weight_export.json` | 源与目标路径、文件大小、SHA256、Tensor 一致性、版本标记等 |
| `final_weight_inference_verification.json` | 严格加载与一次真实样本前向的检查结果 |
| `wandb_completion_verification.json` | 本地与远端指标的完整性核对结果 |
| `INFERENCE_WEIGHTS.md` | 此次导出权重的具体使用说明 |

[示例工程与验证脚本](../workspace/piper_elevator_vjepa21_384_h2_state512_corrected_bs16_ga4_2ep_2gpu01_20261011/README.md)中的导出脚本固定了该次运行路径，不能不修改就用于另一轮训练。

## 7. 整理和归档时保留什么

需要继续训练时，保留整个目标 checkpoint 目录及匹配的配置、数据身份记录、代码环境信息；不能只留其中一个优化器分片。只需推理时，至少保留推理权重、对应配置、归一化统计和必要基础模型资源；删除优化器状态后不能再依靠该份精简包恢复原来的训练现场。

配置、数据划分、来源记录、日志和轻量验证报告有助于追溯，应随权重归档。正式训练断点的清理应先明确保留策略；验证产生的临时权重、缓存和中间文件按项目约定在验证后及时清理。

相关实现入口：[训练保存与恢复](../starVLA/training/train_starvla.py)、[推理加载器](../starVLA/model/framework/base_framework.py)、[配置与统计读取](../starVLA/model/framework/share_tools.py)、[全局窗口归一化](../starVLA/training/trainer_utils/window_normalization.py)、[W&B 转发器](../scripts/relay_wandb_metrics.py)。ZeRO 分片原理可参考 [DeepSpeed 官方文档](https://deepspeed.readthedocs.io/en/stable/zero3.html)。
