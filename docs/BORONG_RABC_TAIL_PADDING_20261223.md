# RA-BC 尾部补齐

## 规则

| 项目 | 行为 |
| --- | --- |
| 补齐长度 | `N = action_start_offset + (action_horizon−1) × action_stride` |
| H16 示例 | offset=1、stride=3 → N=46 个原始时间步 |
| 动作目标 | 超出 episode 时重复末帧关节姿态，参与 FM loss |
| 训练起点 | 仍为原始 `0…L−1`；不新增起点，不写回原视频或 Parquet |
| 进度 | b1/b2 及其进度值不变；末阶段终点由 `L−1` 延至 `L−1+N` |
| RA-BC 增量 | `p_extended(t+N) − p_extended(t)` |
| 自动 kappa | 在最终保留的训练起点上统计进度增量均值 |
| RTC 已知前缀 | 作为条件，不计算前缀位置的动作预测 loss |
| 世界模型 | 补齐视频不变为有效的未来视觉监督 |

阶段内分段线性进度来自边界标注，不是新 SARM 网络预测，也不是新采集的真实运动。补齐目标与正常目标具有相同动作有效性，但仍受该样本的 RA-BC 权重影响。

## 配置入口

完整配置见[训练模板](../workspace/template/train.yaml)。

| 配置项 | 值 / 说明 |
| --- | --- |
| `datasets.vla_data.require_full_horizon` | `false` |
| `datasets.vla_data.treat_action_padding_as_valid` | `true` |
| `datasets.vla_data.sarm_stage_padding` | `repeat_last` |
| `trainer.sample_weighting.enabled` | `true` |
| `trainer.sample_weighting.kappa` | `auto` |
| `trainer.sample_weighting.statistics_scope` | `retained_train_anchors` |
| `trainer.sample_weighting.tail_padding.enabled` | `true` |
| `trainer.sample_weighting.tail_padding.frames` | `auto`，必须等于最远动作偏移 |
| `trainer.sample_weighting.tail_padding.progress_mode` | `boundary_piecewise_linear` |
| `trainer.sample_weighting.tail_padding.add_training_anchors` | `false` |
| `boundary_path` / `phase_proportions` | 边界 CSV 与各阶段进度占比；按数据设置 |

输入 progress sidecar 必须是原始长度的边界进度；加载器只施加一次扩展。不要事先延长 sidecar 再让加载器延长一次。错误边界、长度或不兼容 padding 配置会阻止启动。

| 关闭方式 | 效果 |
| --- | --- |
| `tail_padding.enabled: false` | 恢复旧进度截断方式 |
| `sample_weighting.enabled: false` | 关闭 RA-BC；动作补齐是否计入 loss 仍由数据配置控制 |

历史工程没有配置该功能时保持原行为。恢复契约记录进度来源、边界身份与补齐参数；新代码不会追溯改变旧权重。

实现：[rabc_tail_padding.py](../starVLA/dataloader/rabc_tail_padding.py)、[数据加载器](../starVLA/dataloader/lerobot_v3_datasets.py)、[provenance.py](../starVLA/training/trainer_utils/provenance.py)。
