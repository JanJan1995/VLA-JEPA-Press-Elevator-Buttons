# EE-pose：未来实测标签、SARM、SO(3) Loss 与连续 RPY

创建：2026-08-17；更新：2026-08-21

## 1. 本轮目标

本轮保持数据集与任务目标不变：

```text
/home/chenzijian/datasets/wall-oss-flow/
press_elevator_button_0617_all_buttons_ep120_j6_rot6d
```

模型仍然预测 9 维绝对 EE pose：

```text
[XYZ(cm), Rot6D 第一行 3 维, Rot6D 第二行 3 维]
```

本轮只改变训练标签时间关系、样本权重、旋转损失和推理端 RPY 转换：

1. 输入使用 `observation.ee_state[t]`。
2. 标签使用 `observation.ee_state[t+1, t+4, t+7, t+10, t+13, t+16, t+19]`。
3. episode 末尾使用 `first_last`，不足的未来帧重复最后一帧，并全部作为有效 action。
4. 使用 `policy_keep_ranges` 删除 idle/invalid policy sample。
5. 使用 SARM RA-BC 权重调整保留样本的 action loss；JEPA world-model loss 不加权。
6. action head 增加 SO(3) geodesic 辅助损失。
7. 推理端先选择参考当前实测姿态的连续 RPY，再调用 `EndPoseCtrl`。
8. 连续 RPY 不安全时保持当前实测朝向，只继续执行 XYZ。

## 2. SO(3) 是什么

SO(3) 是所有合法三维旋转矩阵组成的集合。一个合法旋转矩阵必须满足：

```text
三个轴互相垂直；
每个轴长度为 1；
保持右手坐标系；
行列式为 +1。
```

它表示的是物理朝向本身。Rot6D 和 RPY 只是描述这个朝向的两种方式：

```text
Rot6D → 适合神经网络预测，连续性较好
RPY   → Piper EndPoseCtrl 的接口格式，存在间断点和奇异点
SO(3) → 两种表示背后的真实物理旋转
```

因此训练时保留 Rot6D 标签，但比较旋转误差时先把 Rot6D 投影成合法旋转矩阵，再比较真实朝向。

## 3. SO(3) 辅助损失放在哪里

代码位置：

```text
starVLA/model/modules/action_model/GR00T_ActionHeader.py
```

现有 action head 预测的是 flow velocity，不是最终 clean action。计算顺序为：

```text
预测 clean action = 带噪 action + (1-t) × 预测 velocity
```

然后：

```text
预测 clean action
    ↓ 使用 train split 的 min/max 做可求导反归一化
物理 Rot6D
    ↓ Gram-Schmidt 正交化
预测旋转矩阵 R_pred

真实 action
    ↓ 使用相同 min/max 反归一化
真实 Rot6D
    ↓ Gram-Schmidt 正交化
真实旋转矩阵 R_gt
```

相对旋转为：

```text
R_error = R_pred × R_gt 的转置
```

训练使用：

```text
SO3 loss = 平均值(1 - cos(旋转误差角))
```

日志另外记录易读的角度误差：

```text
action_rotation_error_deg
```

最终 action loss：

```text
action_loss = flow_matching_loss + rotation_loss_weight × SO3_loss
```

SARM 对上述完整 `action_loss` 使用同一份样本权重。JEPA world-model loss 不使用 SARM 权重。

## 4. 训练代码改动

### `GR00T_ActionHeader.py`

新增：

- `rotation_6d_rows_to_matrix()`：把第一、第二行 Rot6D 投影到 SO(3)。
- `so3_geodesic_auxiliary_loss()`：计算每个样本的 SO(3) loss 与角度误差。
- `configure_action_normalization_stats()`：接收 train split 的 action min/max。
- 从预测 velocity 重建 clean action。
- 返回 `action_flow_loss`、`action_rotation_loss`、`action_rotation_error_deg` 和总 `action_loss`。

归一化统计 buffer 使用 `persistent=False`，不会改变 checkpoint 的 state-dict contract，旧权重仍可严格加载。

### `VLA_JEPA.py`

- 对 `repeated_diffusion_steps=4` 的每次 noise 重复分别计算 loss。
- 再对同一原始样本的 4 次结果求平均。
- 将各 loss 分量返回给 trainer 记录。

### `train_starvla.py`

- 模型训练前把 train split 的 action min/max 传给 action head。
- 没有 SARM 时，总训练 loss 只累加一次 `action_loss + wm_loss`，诊断分量不会重复反向传播。
- 有 SARM 时，对总 action loss、flow loss 和 rotation loss 使用同一批样本权重。
- WandB 记录旋转 loss 和角度误差。

### `lerobot_v3_datasets.py`

- `padding_strategy: first_last` 被显式解析和校验。
- 该策略要求 `require_full_horizon: false`。
- 该策略要求 `treat_action_padding_as_valid: true`。
- `state_key` 与 `action_key` 同为 `observation.ee_state` 时，只请求一次稀疏时间序列，再切为当前输入和未来标签。
- `action_stride` 默认值为 3；当前 horizon 请求 `[0, 1, 4, 7, 10, 13, 16, 19]`。
- `policy_keep_ranges` 决定哪些 frame 能成为 policy sample，并阻止未来窗口跨越中途 invalid 区间。

## 5. 新训练项目

2026-08-17 的 stride-1 训练已经结束；数值和实机结论保存在该实验目录的
`TRAINING_RESULT_ANALYSIS.md`，权重已按要求清理。

下一轮待确认目录：

```text
/home/chenzijian/workspace/VLA-JEPA/workspace/
piper_elevator_obs_future_s3_firstlast_keep_h7_sarm_so3_bs8_ga8_23010_1gpu1_20260821
```

文件：

```text
train.yaml
train.sh
deepspeed_zero2.yaml
ds_config.json
policy_keep_ranges.json
```

建议训练参数（尚未启动）：

```yaml
per_device_batch_size: 8
gradient_accumulation_steps: 8
max_train_steps: 23010
num_warmup_steps: 1151
save_interval: 5000
eval_interval: 5000
eval_ratio: 0.1
split_seed: 42
action_stride: 3
```

GPU 1 单卡全局 batch size：

```text
8 × 1 GPU × 8 gradient accumulation = 64
```

应用 keep ranges 和 stride-3 边界过滤后，train split 共 245,424 个样本，eval split
共 27,738 个样本。每个 epoch 为 3,835 个 optimizer steps；`23010 = 3835 × 6`。
DeepSpeed ZeRO-2 不使用 optimizer/parameter CPU offload。

## 6. 新增训练参数

### `rotation_loss.enabled`

是否启用 SO(3) 辅助损失。只有 9 维 EE-pose Rot6D 训练才应开启。

### `rotation_loss.weight`

SO(3) loss 加入总 action loss 的权重。当前起始值为 `0.1`。正式训练需要同时观察 flow loss 和 rotation loss 的量级。

### `rotation_loss.start_dim`

Rot6D 在 action 中的起始下标。9 维 action 的前三维是 XYZ，所以 Rot6D 从下标 `3` 开始。

### `rotation_loss.rotation_dim`

旋转编码长度，Rot6D 固定为 `6`。

### `action_start_offset`

训练标签相对当前帧的起始偏移。值为 `1` 表示标签从 `t+1` 开始，不把当前状态本身作为第一步标签。

### `action_stride`

相邻 action 标签之间的原始帧间隔。当前值为 `3`，horizon 仍为 7，但最后一个目标从 `t+7` 延伸到 `t+19`。

### `policy_keep_ranges_path`

指向半开区间格式的 policy 采样清单。人工 initial invalid interval 优先；未人工标注开头的 episode 默认删除 frame 0～27。该文件过滤 policy sample，不修改源数据集。

### `padding_strategy`

`first_last` 表示越过 episode 边界时重复首帧或末帧。本轮主要使用末尾重复，使模型在按下按钮后学习保持最终位置。

### `treat_action_padding_as_valid`

值为 `true` 时，重复出来的末尾 action 不会被 mask 掉。当前 horizon 的 7 个目标全部参与训练。

### `sample_weighting`

读取 SARM progress sidecar，计算到最后目标 `t+19` 的 progress 增量并生成 RA-BC 样本权重：

```text
明显前进的片段：权重 1
轻微前进或停止：软权重
progress 倒退：权重 0
```

数据集内容没有被修改，SARM 只是改变各训练样本对 action loss 的贡献。

## 7. WandB Loss 与训练指标速查

### 7.1 最少只看这四张图

WandB 指标很多，但日常判断训练是否正常时，建议只保留下面四张主图：

| 优先级 | 指标 | 主要回答的问题 |
| --- | --- | --- |
| 1 | `eval/action_loss_sarm_weighted` | SARM 关注的有效运动片段是否在改善？ |
| 2 | `eval/action_loss_unweighted` | 保留的全部 eval sample 上，未来 EE-pose 整体预测是否在改善？ |
| 3 | `action_loss` | 训练集上经过 SARM 加权后的 action loss 是否总体下降、是否出现发散？建议在 WandB 中开启平滑。 |
| 4 | `learning_rate` | 当前处于 warmup、正常学习还是 cosine 衰减尾声？用于解释 loss 变化速度。 |

辅助查看：需要判断世界模型分支时再看 `eval/wm_loss`；需要判断 SARM
是否工作时再看 `sample_weight_mean` 和两个 fraction。其余 `_unweighted`、耗时和
样本数指标可以折叠到单独的诊断面板，不必一直盯着。

### 7.2 真正参与反向传播的关系

当前配置中的 SO(3) 权重是 `0.1`，JEPA world-model loss 也已在模型内部乘过
`0.1`。计算关系如下：

```text
单个样本的原始 action loss
  = action_flow_loss + 0.1 × action_rotation_loss

每个 micro-batch 的加权 action loss
  = 该 micro-batch 中所有 (SARM 权重 × 原始 action loss) 之和
    ÷ 该 micro-batch 的 SARM 权重之和

训练时记录的 action_loss
  = 8 次 gradient accumulation 对应的 micro-batch 加权 loss 平均值

真正用于反向传播的 total loss
  = 训练时记录的 action_loss + wm_loss

其中：
wm_loss = 0.1 × VJ predictor 的原始 L1 loss
```

当前代码**没有把 `total_loss` 作为独立字段上传到 WandB**。因此不要误以为
`action_loss` 就是整个训练目标，也不要再次手动给 WandB 中的 `wm_loss` 乘
`0.1`：日志里的 `wm_loss` 已经乘过了。

### 7.3 Action 与 SO(3) 指标

| WandB 指标 | 是否参与优化 | SARM 加权 | 含义 | 如何阅读 |
| --- | --- | --- | --- | --- |
| `action_loss` | 是 | 是 | `action_flow_loss + 0.1 × action_rotation_loss` 的加权结果，是 action 分支真正进入总损失的数值。 | 观察平滑后的总体趋势；单点会受当前 batch 的 task 和 SARM 权重影响。 |
| `action_loss_unweighted` | 否，诊断值 | 否 | 同一个 batch 中所有样本原始 action loss 的普通平均。 | 与 `action_loss` 对比，用于判断 SARM 改变了多少训练重心；不要求两条曲线贴合。 |
| `action_flow_loss` | 是，通过 `action_loss` | 是 | Flow Matching 的 velocity 均方误差，覆盖 7 个未来时刻的全部 9 个归一化 action 维度。 | 当前 action loss 的主体。它不是 XYZ 的厘米误差，也不能直接解释为末端偏了多少厘米。 |
| `action_flow_loss_unweighted` | 否，诊断值 | 否 | 不使用 SARM 权重的 flow loss。 | 只用于和加权版本比较，不用于选择最终权重。 |
| `action_rotation_loss` | 是，通过 `0.1 ×` 加入 `action_loss` | 是 | Rot6D 转成旋转矩阵后计算的平均 `1 - cos(旋转误差角)`。 | 无量纲，范围约为 0～2，越小越好；因为数值很小，不适合直接理解物理精度。 |
| `action_rotation_loss_unweighted` | 否，诊断值 | 否 | 不使用 SARM 权重的 SO(3) loss。 | 判断 SARM 是否让模型更关注某些旋转片段。 |
| `action_rotation_error_deg` | 否，诊断值 | 是 | 预测 clean action 与真实 action 的平均物理旋转夹角，单位为度；对 horizon 和 diffusion 重复取平均。 | **最容易理解的姿态精度指标**，越小越好。它不参与反向传播，真正反传的是上一行的 rotation loss。 |
| `action_rotation_error_deg_unweighted` | 否，诊断值 | 否 | 不使用 SARM 权重的平均旋转角误差，单位为度。 | 用于观察整个数据分布，而不是当前 SARM 重点片段。 |

`action_flow_loss` 同时混合 XYZ 和 Rot6D，并且是在归一化空间中计算。当前日志没有
单独记录 XYZ 的厘米误差，因此仅凭 WandB 现有 loss 不能得出“末端位置误差小于
1 cm”。位置精度仍需要离线 eval 指标或实机日志验证。

### 7.4 SARM 指标

当前 SARM 使用从当前帧到 `t+19` 的 progress 增量：

```text
progress_delta = progress[t+19] - progress[t]

progress_delta > 0.09：权重为 1
0 <= progress_delta <= 0.09：使用 0～1 之间的软权重
progress_delta < 0：权重为 0
```

| WandB 指标 | 是否参与优化 | 含义 | 如何阅读 |
| --- | --- | --- | --- |
| `sample_weight_mean` | 间接参与 | 当前 batch 的 SARM 平均权重。 | 越小表示当前 batch 被整体降权越多。它随采样内容波动是正常现象，不是越大越好。 |
| `sample_weight_zero_fraction` | 否，诊断值 | 当前 batch 中权重恰好为 0 的样本比例。 | 这些样本不贡献 action loss；例如 `0.125` 表示 12.5%。 |
| `sample_weight_full_fraction` | 否，诊断值 | 当前 batch 中权重恰好为 1 的样本比例。 | 表示明显向任务完成方向前进的样本占比，不是准确率。 |
| `sarm_progress_delta_mean` | 否，诊断值 | 当前 batch 的平均 progress 增量。 | 用来检查 batch 的任务进展分布；它通过生成 SARM 权重间接影响训练，但本身不是 loss。 |

SARM 只作用于 action 分支，包括 flow loss 和 SO(3) loss；`wm_loss` 不经过 SARM
加权。因此 `sample_weight_mean` 变化时，`action_loss` 和
`action_loss_unweighted` 的相对大小可能发生明显变化，这是预期行为。

### 7.5 World model、训练进度与性能指标

| WandB 指标 | 是否参与优化 | 含义 | 如何阅读 |
| --- | --- | --- | --- |
| `wm_loss` | 是 | VJ predictor 预测未来视觉 latent 与 VJ encoder 目标 latent 之间的 L1 loss，日志值已经乘过 `0.1`。 | 观察长期趋势，不应与 action loss 直接比较大小；两者任务和尺度不同。 |
| `learning_rate` | 否 | 当前第一个 optimizer 参数组的学习率。 | 用于确认 warmup 和 cosine scheduler 是否按计划运行；它不代表所有参数组的学习率。 |
| `epoch` | 否 | `optimizer step ÷ 每个 epoch 的 optimizer steps`。 | 本轮到 `6.0` 表示完成六个 epoch。 |
| `global_batch_size` | 否 | 单次 optimizer update 对应的总样本数，本轮固定为 64。 | 配置核对项，不用于评价模型。 |
| `data_time` | 否 | 每个 micro-batch 获取数据的平均耗时，单位秒。 | 持续异常增大时排查磁盘、视频解码或 DataLoader。 |
| `model_time` | 否 | 每个 micro-batch 前向、反向和 optimizer 相关计算的平均耗时，单位秒。 | 用于训练性能诊断，不评价模型精度。 |
| `step` | 否 | optimizer step，也是 WandB 图的横轴。 | gradient accumulation 内部的 micro-step 不会单独增加该值。 |

### 7.6 Eval 指标

Eval 每 3000 optimizer steps 在按 episode 独立划分的 10% 数据上运行。现在同时记录
普通平均和 SARM 加权 action loss；JEPA world-model loss 始终不使用 SARM 权重。

| WandB 指标 | 含义 | 对应训练指标 |
| --- | --- | --- |
| `eval/action_loss_unweighted` | 保留 eval sample 上的普通平均 action loss。 | `action_loss_unweighted` |
| `eval/action_loss_sarm_weighted` | 使用同一 SARM 规则计算的加权 eval action loss。 | `action_loss` |
| `eval/action_flow_loss_unweighted` | Eval 全集上的未加权 flow loss。 | `action_flow_loss_unweighted` |
| `eval/action_rotation_loss_unweighted` | Eval 全集上的未加权 SO(3) loss。 | `action_rotation_loss_unweighted` |
| `eval/action_rotation_error_deg_unweighted` | Eval 全集上的平均旋转角误差，单位为度。 | `action_rotation_error_deg_unweighted` |
| `eval/wm_loss` | Eval 全集上的 world-model loss，仍然已经乘过 `0.1`。 | `wm_loss` |
| `eval/samples` | 本次参与 eval 的样本数；新配置预检为 27,738。 | 只是数据量核对，不是模型指标。 |

由于 Flow Matching 会随机采样噪声和时间步，eval loss 仍可能有小幅随机波动；本轮用
4 次 diffusion 重复求平均降低了波动，但没有完全消除。选择 checkpoint 时应看多次
eval 的总体趋势，不要只看某一个最低尖点。

### 7.7 推荐的 WandB 面板布局

```text
面板 A：核心质量
  eval/action_loss_sarm_weighted
  eval/action_loss_unweighted
  eval/action_rotation_error_deg_unweighted

面板 B：训练是否稳定
  action_loss
  action_rotation_error_deg
  learning_rate

面板 C：SARM 诊断（需要时展开）
  sample_weight_mean
  sample_weight_zero_fraction
  sample_weight_full_fraction

面板 D：世界模型与性能（需要时展开）
  eval/wm_loss
  wm_loss
  data_time
  model_time
```

对于当前任务，checkpoint 选择优先看 `eval/action_loss_sarm_weighted`、
`eval/action_loss_unweighted` 和 `eval/action_rotation_error_deg_unweighted`，再通过实机
XYZ 精度、碰撞和 J4 连续性做最终确认。
WandB 现有指标不能替代这些实机评价。

## 8. 连续 RPY 推理改动

文件：

```text
/home/chenzijian/workspace/vla_jepa_wts/scripts/ee_pose/piper_ee_pose_utils.py
/home/chenzijian/workspace/vla_jepa_wts/scripts/ee_pose/piper_client_ee_pose.py
/home/chenzijian/workspace/vla_jepa_wts/scripts/piper_client_config_ee_pose.yaml
/home/chenzijian/workspace/vla_jepa_wts/deployment/model_server/server_policy_piper_ee_pose.py
```

新的下发顺序：

```text
Rot6D
  ↓
合法 SO(3) 旋转矩阵
  ↓
枚举等价 ZYX Euler 分支与完整圈偏移
  ↓
选择最接近“当前实测姿态 + 上一次实际命令”的 RPY
  ↓
把选中 RPY 重新构造成旋转矩阵，验证与 Rot6D 目标一致
  ↓
EndPoseCtrl
```

HOLD/settling 阶段会重复发送完全相同的 SDK counts，不再重新运行一次无记忆 Rot6D→RPY 转换。

Server checkpoint contract 同时接受旧版 `action_key: ee_action` 和新版
`action_key: observation.ee_state + action_start_offset: 1`，因此当前 step 25000
旧权重和未来新权重可以共用同一 EE-pose Server 入口。

新增 Client 参数：

```yaml
enable_continuous_rpy: true
continuous_rpy_command_abs_limit_deg: 180.0
max_continuous_rpy_step_deg: 45.0
enable_near_singularity_orientation_hold: true
singularity_pitch_threshold_deg: 80.0
```

安全默认不发送绝对值超过 180° 的 RPY 分量。若边界处无法得到安全的连续表达，并且处于奇异区，则保持当前实测朝向，只发送模型的 XYZ。只有确认具体 Piper 固件接受展开角后，才考虑将 absolute limit 放宽到 360°。

## 9. 不变的部分

- 数据集目录和 task description 不变。
- 模型 action/state 仍为 9 维绝对 J6 EE pose。
- 姿态标签仍为 Rot6D，不使用 RPY 训练标签。
- 推理仍使用 `EndPoseCtrl`，没有切换到 `JointCtrl`。
- 夹爪仍固定为 0 cm。
- VJ encoder 仍使用 `vjepa2-vitl-fpc64-256`。
- 图像仍为 Qwen 224、VJ encoder 256；本轮不切换 384 encoder。

## 10. 下一轮训练前检查

新目录和配置已经建立，但尚未启动训练。正式启动前确认：

1. SO(3) loss 能读取 train split min/max。
2. WandB 同时出现 flow、rotation 和角度指标。
3. SARM 权重统计正确保存。
4. step checkpoint 与最终模型保存正常。
5. 正式步数为 23010，运行设备为物理 GPU 1。

Loader 静态预检已通过；等待用户确认参数后再启动。
