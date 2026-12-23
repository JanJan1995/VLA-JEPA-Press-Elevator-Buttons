# 项目文档导航

EE-SPACE 发布入口：[EE 训练模板](../workspace/template/README.md)。此分支保留 V-JEPA 2.1 的 EE 空间实现；下列历史实验工程为本地文件，不随仓库上传。

更新：2026-10-12。当前工作重点是数据正确性、训练和离线评估；部署暂缓。

## 当前事实与入口

- [训练产物通用说明](TRAINING_ARTIFACTS.md)：断点文件、ZeRO-2 分片、随机状态、推理权重、日志与 loss 加权；含实际目录示例。
- [训练工程导航](../workspace/README.md)：当前配方、资源路径与历史实验。
- [完整架构及训练审查](BLOCKERS.md)：唯一维护的 P0/P1/P2/P3 问题清单，包含证据、处理建议和验收条件。
- [正式训练工程](../workspace/piper_elevator_vjepa21_384_h2_state512_corrected_bs16_ga4_2ep_2gpu01_20261011/README.md)：corrected RoPE、每卡batch16、两轮3835步；训练已完成，推理权重已导出并验证。

规范数据根目录为 `/data/scratch/chenzijian/datasets`，模型根目录为 `/data/scratch/chenzijian/models_zoo`。具体数据快照及模型目录见训练工程导航。

## 参考与历史资料

| 文档 | 用途与状态 |
| --- | --- |
| [泛化研究计划](VLA_GENERALIZATION_IMPROVEMENT_PLAN_20260914.md) | ID/OOD、数据覆盖和消融建议；原有优先级是历史规划 |
| [9D 位姿与 SO(3)/SARM 说明](EE_POSE_SO3_SARM_CONTINUOUS_RPY_20260817.md) | 坐标、归一化及既有技术背景 |
| [Piper 客户端计划](PIPER_EE_POSE_CLIENT_SIMPLIFICATION_PLAN.md) | 部署历史资料，本轮暂缓 |
| [原论文模型图解](vla_jepa_model_comic/VLA-JEPA-illustrated.md) | 原始模型教学材料，8 帧等描述不代表当前 H2/384/state512 配方 |

2026-10-10 删除了已被后续实现取代的 `VLA_JEPA_2_1_384_ADAPTATION_PLAN.md`；其有效信息由当前工程说明和统一审查报告承接。合并删除了 all384 工程重复的 `BLOCKERS.md`，避免多个问题清单互相矛盾。2026-10-11按用户要求进一步清理6个旧测试工程和相关日志；保留轻量审查结论、数据身份基线和图解资源。统一问题清单迁移到docs/BLOCKERS.md。

- [W&B 主要训练图表说明](TRAINING_METRICS.md)：六个常看指标及诊断指标的解释。

- [训练正确性修复与独立 RoPE 版本](TRAINING_CORRECTNESS_20261010.md)：P2-T1/T2/T4/M3、恢复边界和验收证据。
