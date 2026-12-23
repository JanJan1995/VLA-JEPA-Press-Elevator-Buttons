# 训练指标

横轴 `trainer_step` 是 optimizer update 次数，不是 microbatch 次数。

| 指标 | 含义 | 注意 |
| --- | --- | --- |
| `action_loss` | 动作训练损失，开启 RA-BC 时已按样本加权 | 不能直接与 unweighted loss 比较绝对值；当前关节模板关闭 SO(3) 辅助项 |
| `wm_loss` | 未来视觉 latent 预测损失，已乘 `wm_loss_weight` | 属于训练辅助分支，不直接表示任务成功率 |
| `subtask_loss` | 阶段交叉熵，已乘 `subtask.loss_weight` | 当前模板为三阶段，标签描述未来窗口多数阶段 |
| `eval/action_loss_unweighted` | 验证集未加 RA-BC 的动作损失 | 仅配置验证集并启用评估时产生 |
| `eval/subtask_macro_f1` | 各阶段 F1 的等权平均 | 衡量对给定标签的一致性，受标签来源影响 |
| `learning_rate` | 日志中首个参数组的学习率 | Qwen、action 和 base 的实际学习率可以不同 |

| 比较训练结果时固定的条件 | 原因 |
| --- | --- |
| 数据、阶段边界、进度来源、kappa | 决定样本与权重分布 |
| Horizon、stride、RTC 前缀和 padding | 决定动作目标与有效 loss 位置 |
| 评估集与噪声 / 时间采样 | FM loss 本身存在采样波动 |

当前公开模板不划分验证集，因此不会自动产生验证曲线。训练 loss 下降不等同于真机成功率提高。原始日志和 W&B 本地目录不提交 Git。
