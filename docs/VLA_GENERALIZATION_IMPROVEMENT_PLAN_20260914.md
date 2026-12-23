# VLA-JEPA 泛化能力增强计划

> 2026-10-10 状态：本文保留为研究规划，原 P0/P1 列表不代表当前未解决问题；实现状态和当前优先级以 [统一审查报告](BLOCKERS.md) 为准。本轮部署暂缓。

> 状态：研究与执行建议（2026-09-14）  
> 适用基线：Piper 电梯按钮任务、双相机、SARM/RA-BC、稀疏 action chunk stride  
> 核心判断：泛化问题不能只靠替换 V-JEPA 2.1 encoder 解决；必须同时治理评测、数据覆盖、视觉/时序、动作时间尺度、语言 grounding 与部署漂移。

## 1. 目标与优先级

建议优先级：

1. **P0：建立无泄漏的 ID/OOD 基线，并修复训练正确性。**
2. **P1：做 2.0-L/256 与 frozen 2.1-L/384 的单变量对照。**
3. **P1：扩展真实变化覆盖，加入物理有效、时序一致的增强。**
4. **P1：系统消融 action target stride 与执行 horizon。**
5. **P2：增强语言 grounding，控制 VLM 灾难性遗忘。**
6. **P2：在 2.1 收益可归因后，再试 JEPA_WAM joint-target loss。**

泛化验收不能只看 validation loss 或同分布成功率。最终目标是：在相机、光照、背景、目标实例、初始状态、语言表达、控制延迟等受控变化下，成功率下降更小，且安全、平滑和实时性不恶化。

## 2. 先建立正确的评测系统

### 2.1 数据拆分

禁止把同一轨迹的相邻帧分到 train/test。按以下层级建立 group split：

- episode；
- site / scene / elevator；
- object/button panel instance；
- camera mounting session；
- operator / collection day；
- robot hardware instance（若有）。

至少维护三类集合：

```text
ID:       已见环境分布中的新 episode
OOD-1:    每次只改变一个轴
OOD-C:    组合两个或更多变化
```

### 2.2 OOD 轴

以 [LIBERO-Plus](https://arxiv.org/abs/2510.13626) 的受控扰动为骨架：

| 轴 | 本地实例 |
|---|---|
| layout | 面板位置、按钮间距、末端起点 |
| camera | 外参、FOV、高度、轻微旋转、双相机不同步 |
| robot init | 关节/EE 初态变化 |
| language | 同义改写、指代、相对方位、否定与干扰指令 |
| light | 曝光、色温、阴影、反光 |
| background | 墙面、纹理、人员/物体干扰 |
| sensor noise | 模糊、压缩、噪声、掉帧 |

真实部署另加：相机随时间松动、关节磨损/动力学漂移、网络/推理延迟和丢帧。[OpenVLA-OFT](https://openvla-oft.github.io/) 也报告了相机和硬件随时间变化对真实机器人性能的明显影响。

### 2.3 指标

每个 ID、单轴 OOD、组合 OOD 都报告：

- per-task success 与 partial completion；
- bootstrap 95% confidence interval；
- worst-group success，而非只看宏平均；
- collision / safety violation；
- action jerk、旋转误差、恢复率；
- inference latency、控制周期 miss rate；
- 按按钮像素面积、目标距离和相机角度分桶的成功率。

测试集一经固定，不用它调超参；建立单独 validation-OOD。

## 3. P0：先排除“伪泛化问题”

在添加新算法前修复：

1. **双视角跨样本融合**：当前 `reshape(B×V)` 后按 batch `chunk` 的做法在 `B>1` 时可能混合样本，应恢复 `[B,V,N,D]` 后再融合。
2. **padding target**：`video_is_pad` 必须进入 WM loss，避免重复尾帧被当成真实未来。
3. **唯一预处理合同**：消除 dataset resize 与 processor resize 的重复；train/eval/deployment 统一色彩、范围、插值和 crop。
4. **分辨率字段一致**：`image_size` 与 `resolution_size` 统一，部署不能绕开训练预处理。
5. **控制时间戳**：确认稀疏 targets `t+[1,4,7,10,13,16,19]` 没有被执行器误当成七个连续控制 tick。

这些问题会制造噪声、sample leakage 或闭环时间尺度错误；在它们存在时讨论 encoder 泛化收益不可靠。

## 4. 数据是最高回报的泛化杠杆

大规模机器人工作反复显示，跨场景/平台/技能的覆盖比复制同一场景相邻帧更有价值：

- [DROID](https://droid-dataset.github.io/)：76k 轨迹、350 小时、564 场景；
- [Open X-Embodiment](https://arxiv.org/abs/2310.08864)：22 类机器人、527 skills，并观察到跨机器人正迁移；
- [Octo](https://arxiv.org/abs/2405.12213)：在约 800k 轨迹上训练，可适配不同 sensor/action setup；
- [BridgeData V2](https://arxiv.org/abs/2308.12952)：60,096 轨迹、24 个环境，强调技能与环境多样性。

### 4.1 本地采集矩阵

优先新增“变化轴”，而不是只增加帧数：

- 多个电梯/面板/按钮材质与字体；
- 相机安装位置、焦距、曝光、一天中不同时段；
- 不同 EE 起点、靠近路径、遮挡程度；
- 不同操作者/采集日期/机器人状态；
- 失败、恢复和临界成功轨迹，但要有质量标签；
- 指令 paraphrase 与同图不同目标。

每条数据记录 provenance、camera/calibration、control Hz、成功标签、任务阶段和 collection session。

### 4.2 混合与质量控制

- 使用 source-balanced / task-balanced sampler，避免大数据源淹没小而关键的数据；
- 专家成功数据、恢复数据、失败数据分层采样，不把所有数据等价混合；
- 去除近重复轨迹，报告每个 source 的 effective samples；
- 人类视频/通用视频用于表征保持，机器人专家数据负责动作映射，两者指标分开；
- 合成扩展可参考 [MimicGen](https://mimicgen.github.io/) 与 [RoboCasa](https://arxiv.org/abs/2406.02523)，但 sim-to-real 必须单独验收。

### 4.3 RA-BC / SARM 的泛化审计

RA-BC 当前只重权 action loss，WM loss不加权，这个边界首轮保持。但权重过于集中可能降低状态覆盖：

- 按 task/progress/distance-to-goal 分桶画出权重分布；
- 报告 effective sample size 与 top 1% 样本贡献；
- 检查低权重 early/mid-stage 是否被系统性忽略；
- 在 baseline 后消融带 floor 的混合权重：

```text
w_eff = (1 - α) + α · w_RA-BC
```

这只是待验证实验；不能在 encoder A/B 同时修改。`chunk_size` 仍必须等于 final target offset 19。

## 5. 视觉与时序表征

### 5.1 首选实验

只做：

```text
2.0-L / 256 / fixed baseline
vs
2.1-L / 384 / frozen encoder
```

保持 Qwen、action head、SARM/RA-BC、stride、frame count、split、seed 与 global batch 不变。保留 dense patch tokens，不先做全局池化。原始图像低于 384 时，上采样不会创造细节。

### 5.2 预处理与增强

预处理至少 A/B：

- 保比例 resize + task-aware crop/pad；
- square warp（当前/WAM 风格）。

增强应从真实部署偏差估计幅度，并保证同一 clip、双分支 teacher/student 中的 patch 对应关系。可选：

- 小范围 camera/FOV/crop；
- exposure、white balance、shadow、reflection；
- background/table/wall texture；
- sensor noise、compression、motion blur；
- 局部遮挡；
- object layout 和 robot initial pose。

几何变换若改变机器人/目标坐标，必须同步更新 action、EE pose 和 camera extrinsics。不要做会改变左右语义或抓取几何、却不改 label 的随意 flip/crop。相关原则见 [Data Augmentation for Robotic Manipulation](https://arxiv.org/abs/2205.02886)。

### 5.3 temporal consistency 不等于 action smoothness

V-JEPA 2.1 的时序改进是 feature 学习性质；encoder 不知道 camera FPS、action stride 或秒数，也不是 causal recurrent memory。应分别评估：

- 相邻帧/同一目标 patch feature drift；
- 遮挡前后 correspondence；
- action jerk 与闭环恢复。

384 稳定后再独立比较 `num_frames=4 vs 8`。不要同时改变 video frame stride。VLA-JEPA 的公开消融中，video horizon 接近 action horizon 的设置平均更好，但这是实验线索，不是本任务的固定答案。[VLA-JEPA 论文](https://arxiv.org/html/2602.10098)

### 5.4 何时解冻 encoder

- Phase A：encoder frozen，只训 adapter/predictor/action path；
- Phase B：只有确认存在明显 domain gap 后，才试最后 1–2 blocks 或 LoRA；
- encoder LR 设为 head 的约 0.01–0.1，并保留通用视频/图文 replay；
- 监控 frozen reference 与 finetuned feature 的 drift。

小数据上不建议直接 full finetune。

## 6. 动作 chunk、stride 与闭环执行

必须区分四个量：

| 符号 | 含义 | 当前相关值 |
|---|---|---:|
| `H_pred` | 一次预测的 action 点数 | 7 |
| `s_target` | 相邻 target 相隔的原始控制步 | 3 |
| `E_exec` | 每次执行多少步后 replan | 需由部署显式确认 |
| `f_ctrl` | 原始控制频率 Hz | 需记录 |

当前最后 target offset 为：

```text
1 + (H_pred - 1) × s_target = 19 steps
```

对应物理时间必须用 `f_ctrl` 换算。不同 stride 对照时，要明确保持“点数”还是“物理预测跨度”不变，不能两个都变化后归因给 stride。

### 6.1 最小消融

- baseline `s_target=3`；
- 相邻的一个更密和一个更稀设置；
- `E_exec ∈ {1, 当前部署值, H_pred}`；
- 同 wall-clock、seed、控制频率比较 success、jerk、恢复率和 latency。

推荐 receding horizon，通常 `E_exec < H_pred`，必要时测试重叠 chunk / temporal ensemble。[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) 与 [ACT](https://arxiv.org/abs/2304.13705) 都使用动作序列来缓解逐步预测的误差累积。

随机 multi-stride training 只有在加入 `Δt/stride` conditioning 或统一到物理时间节点时才合理；否则相同 token 对应不同真实时间，目标含义模糊。先保留 stride 3 baseline。

JEPA_WAM 的 `pair offset=31` 是视觉 teacher 两端点间距，不是可复制的 action stride。

## 7. 动作表示与跨 embodiment

- 每种 robot/action space 分别归一化；
- 显式区分 absolute/delta、EE/joint、translation/rotation/gripper；
- padding action dims 必须有 mask，并加入 embodiment ID；
- 当前 Rot6D/SO(3) 保留，另报 rotation geodesic error；
- 跨机器人统一空间可参考 [RDT-1B](https://rdt-robotics.github.io/rdt-robotics/) 的 physically interpretable action space；
- 高频自回归 token 若成为瓶颈，可研究 [FAST](https://arxiv.org/abs/2501.09747)，但当前已有 flow/action head，不是首选迁移项。

[OpenVLA-OFT](https://openvla-oft.github.io/) 支持 continuous action chunk、parallel decoding 与 L1 的价值，但 objective 仍应根据数据是否多模态决定；不要仅因某基准更好就替换当前 flow head。

## 8. 语言 grounding 与知识保持

很多机器人策略会利用视觉/场景先验而忽略指令；只增加同分布 demonstration 不一定修复语言 grounding。[LIBERO-Plus](https://arxiv.org/abs/2510.13626) 和 [OpenVLA-OFT](https://openvla-oft.github.io/) 都提示需要单独测语言敏感性。

### 8.1 数据与评测

- 每条轨迹准备多种语义等价 paraphrase；
- 组合动词、对象、楼层/按钮、上下左右相对方位；
- counterfactual batch：相同画面配不同目标指令；
- instruction-swap negative：交换指令后动作应改变；
- 加入无法执行/错误指令，评估拒绝或澄清行为；
- 单列 language-following score，不让视觉 success 掩盖语言忽略。

### 8.2 训练策略

按侵入性从低到高：

1. 冻结 VLM base，只训练 LoRA/action adapter；
2. 5–10% 通用 VLM/web replay + 机器人训练；
3. language dropout 与 counterfactual contrastive loss；
4. FiLM 或更深的语言条件注入。

[OpenVLA](https://openvla.github.io/) 指出 robot-only action tuning 可能损害 web 概念；[π0.5](https://www.pi.website/blog/pi05) 使用多环境、跨 embodiment、语言和高层 subtask co-training；[Knowledge Insulation](https://www.pi.website/research/knowledge_insulation) 则提供了阻止 action expert 破坏 VLM 表征的思路。

## 9. JEPA_WAM 式训练目标：放在第二阶段

[JEPA-WAM](https://arxiv.org/html/2608.09381) 报告 joint current-future patch target 优于 future-only 和 endpoint difference，且训练期 teacher/head 可在部署移除。这值得借鉴，但应在 2.1/384 单变量收益确认后再做。

对照矩阵：

| ID | target | loss | 备注 |
|---|---|---|---|
| W0 | 当前 next-tubelet | L1 | 基线 |
| W1 | 当前 next-tubelet | normalized cosine | 只换度量 |
| W2 | joint current-future | patch cosine | WAM 式，target detached |

要求：

- loss weight warmup；
- teacher/student 使用同步空间增强；
- action token 不泄漏到 future target；
- `pair offset` 用实际 FPS 和 action horizon 选择；
- 不在同一实验同时改 encoder、resolution、stride 和 loss。

## 10. 分阶段实验路线

### Stage A — Prototype / correctness

- 修复 view merge、pad loss、preprocessing 和执行时间戳；
- 固定 ID/OOD suite；
- 建立 2.0 corrected baseline；
- 2.1/384 B=1/2 smoke 与 500–1000 step pilot。

### Stage B — Controlled validation

建议按顺序、一次一个变量：

| 实验 | 唯一主要变量 |
|---|---|
| E0 | 2.0/256 corrected baseline |
| E1 | 2.1/384 frozen encoder |
| E2 | geometry preprocessing |
| E3 | `num_frames` 4 vs 8 |
| E4 | action `s_target` / `E_exec` |
| E5 | 时序一致的视觉增强 |
| E6 | RA-BC weight floor |
| E7 | Qwen online image 224 vs 384 |

只有 E1 在 held-out/OOD 及资源门槛上成立，才把它作为后续共同 baseline。

### Stage C — Generalization expansion

- source-balanced diverse data mixture；
- language paraphrase/counterfactual/VLM replay；
- JEPA_WAM joint target；
- 必要时 last-block/LoRA encoder adaptation；
- 多 seed full training + 真实 OOD rollout。

## 11. 资源与决策门

256→384 每个空间切片 token 从 256 增至 576（2.25×）；当前 4 帧 encoder attention 矩阵理论约 5.06×，本地 predictor 约 4.89×。实际整网还包含不变的 Qwen/action head，必须用 profiler 测量。

- Prototype：单 batch、golden test、1–5% 数据；
- Pilot：少量 seed、固定 OOD 子集和闭环回放；
- Full：只为胜出配置跑完整 23,010 steps 与真机 OOD。

不要在没有 GPU 型号、目标 latency 和 profiler 结果时承诺具体成本。

以下任一条件出现，应把预算优先转向数据/语言/控制，而不是继续扩大 encoder：

- 原始相机没有足够细节，384 只是上采样；
- task-aware crop 无法保留全部关键区域；
- 2.1 controlled A/B 没有 OOD 或小目标增益；
- 显存、吞吐、闭环延迟超预算；
- instruction-swap 证明策略忽略语言；
- stride/execution mismatch 才是主要失败原因；
- RA-BC 导致 effective sample coverage 明显塌缩。

## 12. 近期可执行清单

- [ ] 固定 train/ID/OOD-1/OOD-C manifest 与数据 provenance；
- [ ] 修复 `B=2,V=2` view identity；
- [ ] 将 `video_is_pad` 接入 WM loss；
- [ ] 统一 train/eval/deployment preprocessing；
- [ ] 记录 control Hz 与实际 `E_exec`；
- [ ] 建立 E0 corrected baseline；
- [ ] 跑 E1 2.1-L/384 单变量 pilot；
- [ ] 分层统计按钮尺寸/距离/视角收益；
- [ ] 再排 E2–E7，不并行混改关键变量；
- [ ] 给 RA-BC 报告 weight histogram/effective sample size；
- [ ] 建立 language-swap/counterfactual test；
- [ ] 最后才启动 W0/W1/W2 auxiliary-target 对照。

## 13. 参考资料

- [V-JEPA 2.1](https://arxiv.org/html/2603.14482)
- [VLA-JEPA](https://arxiv.org/html/2602.10098)
- [JEPA-WAM](https://arxiv.org/html/2608.09381)
- [LIBERO-Plus](https://arxiv.org/abs/2510.13626)
- [DROID](https://droid-dataset.github.io/)
- [Open X-Embodiment](https://arxiv.org/abs/2310.08864)
- [Octo](https://arxiv.org/abs/2405.12213)
- [BridgeData V2](https://arxiv.org/abs/2308.12952)
- [MimicGen](https://mimicgen.github.io/)
- [RoboCasa](https://arxiv.org/abs/2406.02523)
- [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)
- [ACT](https://arxiv.org/abs/2304.13705)
- [OpenVLA-OFT](https://openvla-oft.github.io/)
- [FAST](https://arxiv.org/abs/2501.09747)
- [RDT-1B](https://rdt-robotics.github.io/rdt-robotics/)
- [π0.5](https://www.pi.website/blog/pi05)
- [Knowledge Insulation](https://www.pi.website/research/knowledge_insulation)

