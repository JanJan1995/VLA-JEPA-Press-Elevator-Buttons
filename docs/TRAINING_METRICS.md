# W&B 主要训练图表

当前推荐 [六图简版视图](https://wandb.ai/JANJAN-VLA/VLA-JEPA-Piper-EEPose?nw=vl0sq25mupf)，横轴统一为 `trainer_step`（optimizer updates，不是 microbatches）。原完整视图保留。

2026-10-10 起，当前训练入口及共享指标转发器仅上传下表六个指标，关闭自动系统指标采集；`trainer_step` 仅作为隐藏横轴。其它诊断保留在本地日志。已上传的历史指标不会自动删除。

| 指标 | 含义 | 重点看什么 |
| --- | --- | --- |
| `action_loss` | SARM加权的动作训练损失，包含flow matching和加权SO(3)项 | 整体下降趋势、异常尖峰/非有限值 |
| `wm_loss` | JEPA未来视觉特征预测损失，已经乘配置权重 | 辅助任务是否学习；下降不等于动作任务成功率提升 |
| `subtask_loss` | 三阶段分类交叉熵，已乘 `framework.subtask.loss_weight=0.1` | 分类分支是否稳定学习 |
| `eval/action_loss_unweighted` | 验证集动作损失，不加SARM样本权重 | 与自身历史比较；训练下降但验证持续上升需要检查。不能直接与加权train loss比较绝对大小 |
| `eval/subtask_macro_f1` | 三类阶段的F1等权平均，范围0–1 | 越高越好；当前标签来自SARM，表示伪标签一致性，不是独立人工准确率 |
| `learning_rate` | 当前日志记录的首个参数组学习率 | warmup与衰减是否正常；不是所有模块相同学习率 |

分类优先看F1，动作优先看验证动作loss，结合三个训练loss。T2修复后的三个主训练loss按整个双卡GA窗口归一化并汇总；其它本地诊断仍可能是rank0局部值；最新10-step测试每次eval仅2batches/rank（此前1000-step配置为64），并非完整验证集，flow loss还含随机noise/time波动。不应从这些曲线直接推断机器人任务成功率。

`action_rotation_error_deg` 可作为补充看旋转几何误差；它来自训练的flow重建，不等同于真实执行末端误差。`wm_fm_shared_hidden_grad_cosine`、梯度范数、有效样本数、RA权重等用于排查，平时不用全部展示。

旧diagnostic run为修复分片而主动停止，随后 `_shardfix` 的1000-step测试也按用户要求停止。最新 `diagnostic10` run已完成10步，W&B转发完成，临时权重已清理。简版视图可选择这些run；修复前后采样行为不同，不应当作严格单变量的同序列续训比较。
