# VLA-JEPA 2.1 / all384 / H2 / state512：数据与训练完整审查

更新：2026-10-11。本文是全项目唯一维护的当前问题清单，随旧测试工程清理迁移到 docs。当前正式配方为 [batch16 / corrected / 两轮训练](../workspace/piper_elevator_vjepa21_384_h2_state512_corrected_bs16_ga4_2ep_2gpu01_20261011/README.md)，已于2026-10-11通过SSH在H200 tmux启动。基线 commit `c7db2b22cc41d39ad9b1988dceefc65fe30072bb`；审查包含当前未提交修改，不等同于该 commit 的结果。

**当前结论：未发现新的确定 P0；P1-T1 重复分片已于 2026-10-10 修复并完成真实双卡启动验证，P1-T2 恢复数据契约缺项仍待修复。** 最新完整 CPU 回归170项通过；P2-T1/T2/T4/T5已修复，M3提供独立corrected版本。完整VLA新进程恢复的样本与loss一致，但BF16参数更新尚未达到逐位一致，见P2-T6及第13节。修复后的真实 sampler train/eval 整轮索引覆盖均为 100%，两 rank 实际读取前缀匹配；原1000-step测试已按用户要求停止，改为10-step快速验证；不等于完整训练与恢复验收完成。SARM 已降级为 P2 评估口径事项，配额阻塞已解除。

最初审查轮只做复现和文档整理；后续按用户明确要求修复了 P1-T1 的生产 loader/trainer，并启动独立 1000-step 测试。该审查阶段未启动正式长训练；2026-10-11经用户确认启动正式训练，见第15节。其他未解决项没有被默认为已修复。部署、外部机器人客户端和闭环执行暂缓，不作为本轮数据/训练验收的前置任务。

## 1. 范围、证据与分级

三个独立 agent 分别审查模型/损失、训练/恢复、真实数据/标注，主 agent 交叉核对代码、资源身份和文档。核对了实际 `vla-jepa` 环境：PyTorch 2.7.1+cu126、Transformers 5.9.0、Accelerate 1.12.0、DeepSpeed 0.16.9。CPU 最小复现用于证明分片、归一化、恢复等机制；不能冒充一次新的双卡训练。

所有 GPU 验证必须先从当前服务器 `ssh H200`（`H200`），然后在 H200 的 conda `vla-jepa` 中执行。两机共享 `/data` 和 `/home/chenzijian` 挂载盘；共享文件可见不表示当前服务器可以直接执行 GPU 测试。本轮新增检查未使用 GPU，现有回归通过 SSH 在 H200 禁用 CUDA 执行。

| 等级 | 判定标准 |
| --- | --- |
| P0 | 当前配置必现的崩溃、严重信息泄漏或整体目标错误；本轮没有确认此类新问题 |
| P1 | 当前训练/验证正确性缺陷、静默恢复语义变化，或长训练必须处理的资源阻塞 |
| P2 | 数值、统计、复现或架构设计风险；按证据量化，不等同于已证明任务效果下降 |
| P3 | 配置维护、日志解释和后续实验事项 |

“已确认”表示代码与最小复现一致；“风险待核验”明确保留证据缺口。下面使用新的编号，避免与旧方案 P1-A/B/D 混淆。

## 2. 模型和数据实际流向

```text
当前双相机 RGB + 指令 → 同一 384 letterbox → Qwen3-VL
  ├─ action queries → JEPA predictor 的条件
  ├─ policy queries → DiT 的条件
  └─ 独立 subtask hidden[2048] ──────────────┐
当前归一化机械臂 state[9] → shared state_encoder[768]
  ├─ DiT：7 个未来 9D 位姿的 flow matching + SO(3) loss
  └─ 与 subtask hidden 分别 LN → concat[2816] → 512 → 3
H2 视频 offsets[0,6,12,18] → 双视角 frozen V-JEPA 2.1
  ├─ 仅前 2 帧独立编码 → context → predictor
  └─ 完整 4 帧编码 → 后一 temporal block → detach teacher target
```

- FPS 30；动作 offsets `[1,4,7,10,13,16,19]`，不是视频 offsets 的逐帧动作。当前第一 temporal block 含 `[0,6]`，是训练时 predictor 的 context；在线动作策略仍只读当前图像/语言/state。未来信息不能进入 Qwen 当前输入或 DiT 条件。
- 两视角先恢复 `[B,V,T',S,D]` 再融合为 `[B,T',S,V*D]`。当前实现已经修正历史 B/V 混排问题。
- raw 640×480 图像 letterbox 成 384×288 内容和上下各 48 像素黑边。Qwen processor 禁止二次 resize/crop；每图 grid `[1,24,24]`，merge 后 144 visual tokens，双图 288。Qwen hidden width 2048 不变，交给下游的显式任务 query 数量不随分辨率增加。
- state encoder 每个原始 batch 只执行一次，DiT 的 diffusion repeat 重复其特征。分类梯度和动作梯度共同更新它；分类结果没有直接回灌为动作条件。
- invalid 视频/动作在进入非因果编码器或 DiT 前已清洗，loss 使用有效 mask。synthetic hold 需要显式 success=true、实际末帧 stage2，最多延长 14 帧，不跨 keep gap，raw masks 保留。
- 以上是本地代码和已有专项测试的结论；[Qwen 官方说明](https://github.com/QwenLM/Qwen3-VL) 支持动态图像处理能力，但不能替代本项目 grid 和几何一致性的实测。

## 3. P1：正式训练优先处理

### P1-T1：双重分片【2026-10-10 已修复，真实双卡覆盖验证通过】

修复前：工厂 DistributedSampler 先按 rank 分配一半数据，Accelerate.prepare 再对各 rank 的部分数据切一次，联合只覆盖约半数。

修复后：LeRobot v3 有/无独立 eval 两条路径均去掉工厂 DistributedSampler；Accelerate 唯一负责分片。prepare_data 开启 use_seedable_sampler=True、data_seed=42，保证两 rank 从同一随机排列取互补部分，不受各 rank 模型 RNG 的 seed+rank 影响。epoch 更新使用 prepared loader.set_epoch，让每轮更换排列。

验证：修复前新的真实双 CPU rank 回归触发17个失败子案例，修复后全部通过；完整124项CPU回归通过。H200 真实双卡启动后 train 245424/245424 唯一覆盖，遗漏0、重复0；eval 27738/27738 唯一覆盖，遗漏0，但为补齐 batch 处理27744项（重复6项）。eval重复计入loss的问题仍属于P2-T3，不能宣称已一并修复。两rank实际读取前64个source IDs与真实prepared sampler预演一致，DeepSpeed步数与sync更新一致。新run使用 `_shardfix` 后缀重新开始，没有伪装成旧采样顺序的严格续训。

以下保留修复前证据：

位置：`starVLA/dataloader/__init__.py:147`、`:152` 创建 DistributedSampler，`:162`、`:168` 传入 DataLoader；`starVLA/training/train_starvla.py:223` → `trainer_utils/trainer_tools.py:373` 再执行 `accelerator.prepare`。非独立 eval 的另一个 loader 工厂也需一并检查。

当前安装的 Accelerate 会继续用 BatchSamplerShard 切分已按 rank 切好的 sampler，DeepSpeed 路径也会准备 loader；这与 [Accelerate v1.12.0 源码](https://github.com/huggingface/accelerate/blob/v1.12.0/src/accelerate/data_loader.py) 一致。

| 数据规模 | 两个 rank 合并后的唯一覆盖 | 漏掉 |
| --- | --- | --- |
| 最小例 64 | 32 | 32 |
| 当前 train anchors 245424 | 122720 | 122704 |
| 当前 eval anchors 27738 | 13872 | 13866 |

表中是用真实长度复现分片索引，不是一次解码所有图像的 GPU epoch。训练 shuffle 后各轮遗漏集合可能变化；eval 不 shuffle，会固定遗漏。它还缩短实际 loader 周期，破坏连续阶段边界/抖动评估覆盖。完整 optimizer update 的 nominal batch 仍是 `8×2×4=64`，不能误写成每次更新只剩 32。

建议：只保留一个分片责任方，优先让 Accelerate 处理普通 loader；同时处理 P2-T3 的尾部补齐。

验收：真实 split 和小型可穷举 split 均检查跨 rank 样本 ID 并集、重复、遗漏与每轮变化；完整 eval 覆盖所有 eligible anchors，并检查 episode 内连续边界。不能仅用 loss 有限或训练完成两步验收。

### P1-T2：完整恢复未锁定数据、相机顺序和监督语义【已确认缺口，未修复】

位置：`trainer_utils/provenance.py:35` 至 `:44` 的 policy contract；`lerobot_v3_datasets.py:973` 至 `:1005` 重新计算 split/statistics/RA；`dataloader/__init__.py:178` 写入新统计；恢复身份检查在 `train_starvla.py:315`。

分别修改 `split_seed`、`eval_ratio`、`img_keys` 顺序、`data_mix`、keep/SARM 配置或 RA 参数，现有契约不能完整检测。已做独立字段替换复现。当前未发现原样 resume.yaml 已发生这种变化，但严格参数 load 无法阻止未来的静默语义变更：相机倒序会改变融合特征；换 split 可把训练过的 episode 放进 eval，并重算动作归一化；同路径替换 SARM/keep 文件会改变监督。

建议：保存并校验有序相机、数据快照身份、实际 train/eval episode IDs、训练归一化统计 SHA256、keep/SARM/progress 内容哈希、采样/RA 配置。恢复前保留来源 checkpoint 元数据，不先覆盖成新数据。新数据 warm-start 与完整 resume 应是明确不同的操作。

验收：逐项篡改都 fail closed；完全相同的数据与配置可恢复；仅移动内容相同的资产时使用明确的身份迁移机制，不能改写 checkpoint 旧身份蒙混通过。

### 原 P1-D1：SARM 来源疑问【已说明，降为 P2-D2】

2026-10-10 数据所有者确认：SARM 训练使用了各 task 约 10% 的标注数据，其中包含一部分当前 VLA 验证数据。原“是否参与过 SARM 训练”的疑问已有解释；不再把此项作为启动训练的 P1 阻塞。具体评估口径、证据边界和后续建议见下方 P2-D2。

### 历史 P1-R1：checkpoint 轮换 quota 峰值【2026-10-10 已解除】

**管理员扩容更新（2026-10-10，经 SSH 实查）：** `/data` 所在 `/dev/md0` 的个人软限额已提高至 **995 GiB**，硬限额 **1024 GiB（1 TiB）**；当前使用 `98837 MiB`（约 **96.5 GiB**），距硬限额约 **927.5 GiB**。当前空间足以支持现有约 33.1 GiB 完整 checkpoint 的轮换。后续仍执行用户要求的验证产物及时清理；home 硬限额仍为 100 GiB，训练产物继续放 scratch。下方 280/300 GiB 是历史额度。

用户授权删除验证产物后，已清理所有既有验证 checkpoint 和导出模型，实际释放 **149.6468 GiB**；quota 从约 247 GiB 降至 `98837 MiB`（约 **96.5 GiB**），`vla_jepa_runs` 仅剩约 416 KiB 的配置、日志和指标。当前空间足以容纳此前估算的两份 checkpoint，原容量阻塞解除；后续仍按实际占用检查。清理明细见 [validation_artifact_cleanup.json](../output/p0p1_validation/audit_20261010/validation_artifact_cleanup.json)。历史 smoke 的 steps_2/steps_3 均已删除，不能再直接使用旧 resume 路径；验证结果仍有效，但重跑需重新生成断点。

以下为清理前的历史判断，保留以说明问题来源：

2026-10-10 经 `ssh H200 quota -s` 再确认：scratch 已用约 247 GiB，soft 280 GiB、hard 300 GiB；home 约 40243 MiB、hard 100 GiB。历史完整 DeepSpeed checkpoint 约 34 GiB。

若保留当前 smoke 等产物、不扩容或清理，按历史 34 GiB 体积估算，新正式 run 先保存一份约到 281 GiB，下一次先写新 checkpoint 再删该 run 旧 checkpoint 时峰值可能约到 315 GiB，预计超过 hard limit。这是容量预测，不是已复现一次正式保存失败；final_model、日志等还需要额外余量。`save_total_limit: 1` 不能免除这段同时存在两份的峰值，其他 run 的 smoke 不会被本 run 自动清理。

建议：正式启动前明确腾出空间、增加配额或选定合适存储，并保留新保存失败时可恢复的旧断点。本轮没有删除权重、checkpoint 或用户实验输出。禁止以整个文件系统 free space 替代用户 quota。

验收：按实际完整 checkpoint 体积证明两份并存有余量，并测试一次完整 save/load/轮换和失败后旧断点保留。

## 4. P2：训练统计、复现与模型风险

**最新状态：** P2-T1/T2/T4已修复并完成CPU、H200双卡小模型及完整VLA短测；P2-M3已实现独立corrected版本并通过完整VLA两步验证，legacy仅为旧权重兼容保留。T5已在本次种子检查中修复；T3、M1/M2/M4、D1/D2仍按下表跟进。新增T6记录BF16跨进程恢复未逐位一致的观察，不混同于已解决的数据游标问题。P1-T2完整数据身份契约仍未解决。

| 编号 | 当前证据、影响和触发条件 | 建议与验收 |
| --- | --- | --- |
| P2-T1 恢复数据游标【已修复】 | 保存epoch/cursor/总microbatches并锁定world size、GA、batch、seed和长度；迭代隔离模型RNG；完整VLA新进程恢复2→3，两rank后续4批样本及三项loss与连续训练一致 | 旧断点缺游标或训练语义标记时拒绝严格resume；当前仅确定性LeRobot v3。数据内容身份仍由P1-T2跟进，BF16参数非逐位一致另见T6 |
| P2-T2 跨rank/GA加权口径【已修复】 | 完整GA窗口跨rank统计动作有效权重、WM有效对及分类样本分母；反传补偿DS平均，主loss日志也按全局窗口聚合 | 真实H200双卡小模型对照全局拼接参考，参数误差最大1.49e-8；全零动作权重和WM有效数测试通过；完整VLA BF16训练通过。辅助诊断仍可能是局部均值 |
| P2-T3 eval 尾部重复计数 | 修复双重分片后仍有 Accelerate even_batches padding。N=65/b8/2rank 处理 80 项、65 唯一；当前 loss all_reduce 未去重，subtask record 自身去重不能修复 action/WM 分母 | 可靠 padding mask，或按稳定样本 ID gather 每样本分子/分母并去重；完整 eval 的唯一数应等于实际样本数。不要直接关闭 even_batches 引入 rank 不等步数 |
| P2-T4 epoch尾部不足GA【已修复】 | 关闭sync_with_dataloader，跨epoch继续取数据直到凑满GA4；更新边界与完整窗口一致，不丢弃尾批 | CPU覆盖尾部与恢复，真实H200双卡每epoch3批仍每4批更新；完整VLA短测未实际遍历完整epoch，不能冒充全数据epoch尾验收 |
| P2-T5 eval 随机性影响训练【2026-10-11 已修复】 | 评估使用独立固定 seed 100042+rank；进入时保存 Python/NumPy/Torch CPU 与已初始化 CUDA RNG，退出及异常时恢复；评估 loader 固定 epoch0，并恢复每个子模块原有 train/eval 状态 | 5项 CPU 隔离/异常/重复评估测试通过。固定抽样的 flow loss 仍不等于真实动作成功率；本次未启动新 GPU 训练 |
| P2-M1 action 分支提前 BF16 | action/noise/time/velocity 及手写 MSE 在 FP32 reduction 前已被量化；FP32 累加无法恢复丢失精度。toy 小残差 loss 约 2.446 倍，但绝对差仅 2.41e-5，未证明真实任务退化 | 在 FP32 构造 flow target、time 和 loss 算术，仅网络主体混合精度；同真实 batch 做 FP32/BF16 loss、梯度和动作几何对照 |
| P2-M2 SO(3) 统计 buffer 精度 | DeepSpeed `.bfloat16()` 也转换浮点 min/max buffer。当前第 5 个 Rot6D 分量 range 增大 5.8578%；仅 buffer 最大角差 0.04330°，加 action 量化为 0.07672°。**当前数据没有 high==low**；窄范围新数据可能坍缩 | 保留 FP32 canonical stats，初始化后也检查跨度；真实数据角误差测试及窄范围防退化测试 |
| P2-M3 predictor继承的RoPE【独立corrected实现通过】 | corrected使用相邻成对频率，legacy逐操作保持旧权重语义；corrected checkpoint保存uint8版本标记，跨版本full/partial/nested load拒绝 | 15项版本/旋转/加载测试通过，独立fresh predictor完整VLA双卡2步通过、权重全部有限。corrected不能等价加载legacy predictor；效果优劣仍需独立实验 |
| P2-M4 WM 尺度与条件语义 | 2.0/2.1 encoder 最终 affine norm 不同，raw latent loss 的尺度不可直接跨版本比较；predictor 条件是从当前图文学到的 query，并非真实未来控制量。模型可以运行，尚不能证明已学到受动作控制的动力学 | 测各 loss/梯度尺度与 latent 方差；warm/fresh、WM 开关、query 打乱/移除做受控消融，观察动作指标与条件敏感性 |
| P2-D1 keep 与 RA 校准口径 | 统计使用全 train 帧，实际采样是 keep 后 anchors；RA delta mean 0.07563 对 0.08208（约 +8.5%）。当前位置/姿态 min/max 差异很小，未发现 eval 参与归一化 | 明确全 train 或可训练 anchors 的统计口径，记录有效集合；更改校准需新实验身份，不能假装与原 resume 等价 |

训练项的具体行号、公式和复现见 [training_audit.md](../output/p0p1_validation/audit_20261010/training_audit.md)。模型项见 [模型专项审查](audit_20261010/model_loss_architecture_review.md)。混合精度控制应遵循 [PyTorch AMP 官方文档](https://docs.pytorch.org/docs/stable/amp.html)，不能假设禁用 autocast 就自动把已有 BF16 张量恢复为 FP32。RoPE 的历史兼容问题可交叉参照 [Meta 官方 PR #15](https://github.com/facebookresearch/vjepa2/pull/15)。

### P2-T6：BF16独立进程恢复参数非逐位一致【新增观察，原因待定】

完整VLA从第2步恢复至第3步：两rank后续样本完全一致，action/WM/subtask三个全局loss逐值一致，但模型1646个tensor中552个有差异，最大绝对差2.44140625e-4。FP32小模型同进程恢复参数完全一致，因此当前只能确认完整模型的数据位置和前向损失复现；不能声称完整BF16参数更新bitwise一致，也不能直接归因于某个算子的非确定性。没有证据证明该差异造成任务效果下降。后续若要求严格数值复现，应独立检查梯度归约、混合精度和GPU算子确定性。详细证据归档 `full_vla_resume_comparison.json`。额外CPU抽样发现FP32 master与Adam moments也有微差；实际恢复日志明确`load_from_fp32_weights=True`，没有发现漏恢复master的证据。FlashAttention默认非确定性backward与现象相容，但未做隔离对照，不能确定归因；详见`resume_fp32_optimizer_samples.json`。

### P2-D2：已知少量 SARM 训练重叠，保留评估口径说明【原 P1-D1】

**数据所有者说明（2026-10-10）：**“是的，这些数据参与过生成标签的SARM训练，但可能只是很小的一部分。因为我当时在训练SARM模型时，对于每一个task，只用了其中大概10%的数据做标注，开始训练SARM模型。因此，影响会很小。”

据此，部分 VLA eval 数据曾参与 SARM 训练是已知的数据构建方式，不再视为来源不明的高优先级阻塞。当前 VLA 自己的 train/eval episode split 仍不重叠；本轮不要求为此重新训练 SARM 或改动现有 split。

需区分事实与影响判断：每 task 约 10% 是所有者对 SARM 标注/训练比例的说明，不能直接等同于 VLA eval 中的精确重叠比例，也不能仅由比例证明指标偏差很小。先前可读的同 run `004000` 配置有 144 个 SARM train episodes，与当前 143 个 VLA eval episodes 交集 20（约 14.0%）；这一数量仍是该配置的交集结果。实际标签推理记录指向 `003500`，没有其完整 manifest，因此不能把 20/143 无条件当作实际 checkpoint 的精确交集；所有者说明确认部分重叠，但没有补齐精确 episode 名单。

**处理方式：** 允许继续当前方案，优先修复 P1-T1/T2。后续评估保留全体 VLA eval 指标；在实际 SARM 训练名单可得时，再并列报告 SARM-seen 与 SARM-unseen 子集及各自样本量。当前 004000 名单可作带明确来源标记的参考分组，不能冒充 003500 的准确分组。是否有显著影响需看两组指标与任务组成，不能只看交集数量。

即使 SARM-unseen 子集没有训练重叠，与其伪标签的一致性仍不等于人工 ground truth 准确率；若要报告真实阶段判断质量，可补充少量独立人工标注。动作误差与阶段标签一致性分开解释。精确 checkpoint/episode 来源补齐作为后续可追溯性事项，不单独阻塞本轮训练。尚未实现这些分组指标，本次仅更新审查结论。

时间分布的少量负尾来自既有采样公式，不单独作为新致命 bug；时间 BF16 量化并入 P2-M1。共享 state encoder 的多任务梯度可能竞争，但目前无确证冲突，先监测分任务梯度和 held-out 动作指标，不先拆分网络。

## 5. P3 和暂缓事项

- 当前工程 `deepspeed_zero2.yaml` 指向前一个 H2 工程的 `ds_config.json`。两份内容当前一致，无已发生的 GA 错误，但存在跨工程隐式依赖，后续整理成自包含配置。
- rank0 训练日志是局部 loss/诊断范数，不应读成所有 GPU 的全局值；应标注或按分子/分母聚合。
- episode 随机切分是 ID 验证，不是跨采集场景/日期/按钮面板的 OOD 证明；真实元数据可用后建立 group split。单一任务语言可能被忽略，做指令交换/目标歧义消融；当前没有证据证明发生语言失效。
- 两步 smoke、4 个 eval batches 不能比较 JEPA 2.1 vs 2.0、warm vs fresh 或新分类头质量。先修正覆盖与评估，再进行足量训练、连续 held-out episode、阶段边界和动作误差实验。
- 部署暂缓：外部 Piper 客户端的图像/state 处理和机器人闭环未验收；旧接口延迟数据只作历史记录，不列为本轮主阻塞。

## 6. 已核对正常的部分与历史证据边界

- 当前数据：1434 episodes、314665 原始帧、30 FPS；train/eval episodes 为 1291/143；eligible anchors 为 245424/27738。SARM 索引与实际帧索引一致，state 非有限数为 0；最终 stage2 为 1434 episodes。归一化只使用 train episodes，没有发现当前 VLA split 直接重叠。
- 用户确认“当前我的数据集中所有的episode最后的状态都是成功完成任务的”，已落成显式 success 标注及来源记录。该历史阻塞已解除，不再要求补标；它只覆盖当前快照，不能自动推广到新 episode。
- 全 384 几何、state512 分类头、一次 state 编码、联合梯度、冻结 teacher、context 独立编码、有效 mask、视角融合等已有专项测试。本轮复审未发现这些修改新引入的确定 P0/P1。
- DeepSpeed optimizer wrapper 的 `zero_grad/step` 是 no-op，由 backward wrapper 在 sync 边界控制真实 step；不能因训练循环逐 microbatch 调用就判定累积被清空。Accelerate 会同步 DS 的 GA4；没有发现当前 scheduler 双重 step 或 state encoder 重复注册到 optimizer。
- 2026-10-09 的 106 项 CPU 测试、H200 GPU0/1 smoke 2 steps、resume 2→3、每卡 peak allocated 约 45.5 GiB，以及 B1/B8 API 测量，均是历史证据，保留在当前工程 `validation.json`。它们证明所测执行链可运行，不证明数据覆盖、准确续训、收敛或实际成功率。
- 官方 parity 使用同一 HF checkpoint 映射回固定 Meta 源码，T2/T4 输出一致；它不是独立原始 Meta checkpoint 与 HF checkpoint 的来源交叉验证。[Meta 官方训练代码](https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa/train.py) 展示其目标归一化/上下文路径，但当前 VLA 训练目标有自己的适配，不能仅凭来源相同宣称方法完全等价。

## 7. 资源位置与路径身份

规范数据根：`/data/scratch/chenzijian/datasets`；当前数据集：`press_elevator_button_0617_all_buttons_ep120_j6_rot6d`。

规范模型根：`/data/scratch/chenzijian/models_zoo`，当前使用 `vjepa2.1-vitl-fpc64-384`、`Qwen3-VL-2B-Instruct`，predictor 来源为 `vla_jepa/Pretrain/checkpoints/VLA-JEPA-pretrain.pt`。不要使用历史截断 ZIP 的 `workspace/vla_jepa_wts/.../final_model.pt`。

旧数据路径实际解析到规范数据目录；旧 home 模型目录是独立副本。本轮逐字节完整 SHA256 检查 Qwen 和 JEPA safetensors 均与规范目录一致，配置 JSON/Python 内容也已比对。证据见 [model_paths.json](../output/p0p1_validation/audit_20261010/model_paths.json)。

本轮保留历史 YAML 和 checkpoint 中的原路径，没有将路径变化冒充为已验证的新运行。之后新运行采用规范路径及新 run_id；旧严格恢复包含 Qwen 绝对路径，需处理身份迁移，而不是直接改路径或 checkpoint 元数据。模型内容身份与物理存放路径宜分离，这是 P1-T2 后续契约设计的一部分。

## 8. 后续修复顺序与可接受验收

1. 唯一分片责任方及共享shuffle种子已修复，真实sampler完整ID覆盖通过。后续单独处理P2-T3 eval补齐去重与连续边界评估。
2. 数据游标已恢复并完成对照；继续完善P1-T2的数据/相机/统计/标注身份契约，并单独核验P2-T6数值复现。
3. 全局加权目标与跨epoch完整GA窗口已实现并验证；后续处理eval去重和独立eval RNG（P2-T3/T5）。
4. SARM 重叠已获所有者说明，按 P2-D2 后续补充来源与分组评估，不再单独阻塞训练；磁盘空间阻塞已解除，启动前例行核对容量。
5. 之后才通过 SSH 在 H200 做新的双卡短跑、保存恢复和完整离线评估。GPU smoke 应加上跨 rank sample ID 统计；无需先解决外部部署。
6. 数值风险先做真实 batch 的 FP32/BF16 对照；RoPE 和 raw WM 目标变化须作为独立版本/消融，不混入兼容修复。

## 9. 审查产物与文档整理

新增复现与原始数据位于 `output/p0p1_validation/audit_20261010/`（本地证据目录，受 output 忽略规则管理）：

- `training_review_cpu.py/json`、`training_audit.md`：分片、恢复、加权、GA 最小复现和源码证据。
- `reproduce_data_audit.py`、`data_audit_raw.json`、`data_audit_reproduced.json`、`data_audit.md/json`：真实数据、SARM 来源交集、keep/RA、Rot6D 误差。原始与再次执行的关键统计一致；脚本未逐一解码全部 MP4，因此没有声称完成全量视频损坏扫描。
- `reproduce_loader_and_identity.py`、`loader_and_identity_repro.json`、`data_identity_repro.json`：真实长度分片与契约字段改变检查。
- `model_paths.json`：规范模型目录与历史副本的完整权重哈希。
- `cpu_regression.log`：本轮通过 SSH 在 H200 禁用 CUDA 执行现有完整 CPU 回归，106 tests 全部通过，无 skipped。该测试集未覆盖双重分片，因此不能覆盖本轮新增发现。
- `audit_manifest.json`：审查时关键代码/配置 SHA256、保护文档哈希、清理清单和链接校验。复现脚本使用 conda `vla-jepa`，从仓库根运行。

[项目文档导航](README.md) 和 [训练工程导航](../workspace/README.md) 统一当前入口。删除过时 `docs/VLA_JEPA_2_1_384_ADAPTATION_PLAN.md`，将 all384 工程重复 `BLOCKERS.md` 的有效内容合并至本文件后删除。泛化研究、位姿说明、部署历史、图解与历史实验保留并标明用途。


## 10. 旧 1000-step 真实双卡诊断（为分片修复已主动停止）

旧run在记录进度约580step时按用户修复要求主动停止，分片证据和W&B指标保留。其临时checkpoint已清理，释放约33.1GiB；W&B终止状态不代表loss发散。以下描述该历史诊断的配置与启动证据。

工程：`../piper_elevator_vjepa21_all384_state512_diagnostic1000_2gpu01_20261010/`。通过 SSH 在 H200 GPU0/1 执行，batch8×GA4×2，1000 optimizer steps，warmup50，每300保存且结束保存1000，只保留最新断点。原 sampler/损失算法未修复，以观察当前问题。H200 禁用进程内 W&B；当前联网服务器读取共享 metrics.jsonl，上传至 [在线 W&B](https://wandb.ai/JANJAN-VLA/VLA-JEPA-Piper-EEPose/runs/c6485eb8083623355cf3)。用户说明 H200 无外网，已采用共享文件转发，无需给 H200 开放外网。

启动前119项CPU回归通过。新增独立诊断入口及6项真实Accelerate sampler测试、7项W&B转发mock测试；原生产trainer未改。诊断输出包括真实prepared sampler的整轮索引预演、实际完成训练的样本身份、DeepSpeed更新边界、SO3统计buffer的prepare前后值、真实microbatch局部/全局归一化差异、梯度诊断和checkpoint文件清单。

**范围限制：**1000steps预计4000microbatches，尚未跨完整epoch；整轮覆盖率是sampler索引预演，必须与实际读取日志分别解释。每次eval限制64batches/rank，不能当全量held-out指标。本次检查保存计划及断点文件结构，不等同于功能性resume，也不覆盖epoch尾窗口或证明所有P2均影响任务效果。

运行目录：`/data/scratch/chenzijian/vla_jepa_runs/piper_elevator_vjepa21_all384_state512_diagnostic1000_2gpu01_20261010`。`train_status.json`记录最终完成/失败；`training_progress.json`记录进度；`distributed_audit/`保存诊断。完成且校验通过后监督程序自动清理本run权重，保留配置/指标/日志/小型诊断。如果失败，先保留现场供排查，再按用户约定清理。

**启动后的实测证据：**真实 H200 双卡 prepare 后 sampler 整轮预演 train 122720/245424（约50.003%），eval 13872/27738（约50.011%）；两个 rank 实际训练读取的前64个 source indices 与预演一致，且未改变CPU RNG。P1-T1 的双重分片已在当前真实进程配置复现，但并不声称1000步已遍历一整轮。首批实际训练的 DeepSpeed engine steps 与 sync updates 一致。两rank SO3 min/max buffers 的prepare后dtype实测均为BF16；首个microbatch的局部rank action均值1.3226836，对照全局加权均值1.3234005（差约-0.0007169），证实P2归一化不等价，但该单批数值不代表整体效果损失。原始数据及检查结果见运行目录 `initial_validation.json` 与 `distributed_audit/`。该旧run已为修复主动停止，新的修复后测试见下一节。

## 11. 修复分片后的历史1000-step诊断与主要 W&B 图表

用户后续要求缩短测试，本run已在约120step停止并清理输出。此处“当前工程/状态”描述当时运行，不是正在运行的任务；精简证据已移至 `output/p0p1_validation/audit_20261010/retired_run_summaries/`，下一节记录10-step替代测试。

当前工程：`../piper_elevator_vjepa21_all384_state512_diagnostic1000_2gpu01_20261010_shardfix/`；保留1000steps、300/600/900/1000保存、GPU0/1、GA4、batch8、测试完成后清理权重。当前状态和独立初始验收在该run输出的 `train_status.json`、`initial_validation.json`。

[新run曲线](https://wandb.ai/JANJAN-VLA/VLA-JEPA-Piper-EEPose/runs/20e3bc119da11b5e3ce8) · [六个主要图表的简版视图](https://wandb.ai/JANJAN-VLA/VLA-JEPA-Piper-EEPose?nw=vl0sq25mupf) · [指标说明](TRAINING_METRICS.md)。已直接查询W&B远端历史，旧run的训练指标确已上传，并非只保存在本地；新run仍采用当前联网服务器转发共享metrics的方式。简版视图独立保存，原完整视图未覆盖。

## 12. 10-step 快速验证及旧产物清理

用户明确要求缩短为10 optimizer steps，每3step保存。工程 `../piper_elevator_vjepa21_all384_state512_diagnostic10_2gpu01_20261010/`，保存步骤3/6/9/10，warmup1，每step记录，eval间隔3且每rank仅2batches。已保留分片修复、共享seed、完整sampler覆盖检查和实际读取追踪。

此前7个scratch验证run目录以及5个历史工程的logs/tmp已清理（共17个目录）；只归档精简配置、统计、指标和验证摘要到 `output/p0p1_validation/audit_20261010/retired_run_summaries`。此前已删除的约149.6GiB初始权重与33.1GiB旧诊断checkpoint不重复计入本次清理量；本次剩余旧输出清理约10MiB。代码、数据集和预训练模型不动。新测试完成后也清理临时权重。


### 10-step 验证完成（2026-10-10 16:50）

已通过 SSH 在 H200 GPU0/1 完成10步，进程退出码0；3/6/9/10的checkpoint保存顺序和最终两份optimizer分片检查通过。每rank实际40个microbatches、320个唯一样本、10次真实optimizer更新；合计640个唯一训练样本，实际前64个样本索引与sampler预演一致。训练sampler整轮预演覆盖245424/245424且无重复；eval预演覆盖27738/27738，仍存在6个补齐重复（P2-T3尚未解决）。整轮预演不是已训练完整epoch的证明；本次也没有功能性resume、epoch尾GA或模型质量验证。

测试已结束，GPU训练进程已退出。自动删除最后checkpoint约33.11GiB，另清理本次tmp缓存及完整预演索引列表，保留覆盖统计、实际样本追踪、配置、指标、日志和文件清单。证据位于 `/data/scratch/chenzijian/vla_jepa_runs/piper_elevator_vjepa21_all384_state512_diagnostic10_2gpu01_20261010/distributed_audit/completion_summary.json`；同级运行目录的 `artifact_cleanup.json` / `intermediate_cleanup.json` 记录清理。W&B转发已完成到step10：[本次曲线](https://wandb.ai/JANJAN-VLA/VLA-JEPA-Piper-EEPose/runs/c2cc6fcbf341424cb590)。

## 13. P2-T1/T2/T4与独立M3修复验收（2026-10-10）

实现与兼容边界见[训练正确性说明](TRAINING_CORRECTNESS_20261010.md)。证据归档 `output/p0p1_validation/training_contract_20261010/`：

- `full_cpu_regression.log`：完整162项CPU测试通过。
- `summary.json`：H200双卡FP32小模型，跨epoch GA4、全局拼接数值参考、零监督窗口和恢复RNG/数据/参数检查。
- `full_vla_resume_comparison.json`：真实完整VLA/BF16，连续3步与新进程2→3恢复；样本/loss一致，参数差异如P2-T6所述。
- `corrected_rope_full_vla.json`：独立corrected predictor双卡2步完成，版本标记正确、完整模型tensor全部有限、两份optimizer分片存在。它不是收敛/质量证明。
- 额外修复完整恢复实测发现的优化器组顺序问题：YAML键重排曾导致分片shape不匹配；现确定排序并保存有序参数名/形状/组与优化器超参，加载前检查。4项CPU测试含实际AdamW跨键顺序恢复后下一更新逐位一致。旧失败证据保存在`optimizer_order_failure/`。

用户要求验证后删除测试训练目录和中间权重；配置快照、日志与总结归档，清理记录见同目录`cleanup_manifest.json`。当时保留了10步 corrected 配方；2026-10-11已删除该测试工程，当前正式入口见第14节。

清理已完成：本轮3个VLA运行目录、上一轮10-step输出目录和本轮临时工程目录已删除；空的`vla_jepa_runs`父目录也已删除。最后清理释放约132.46 GiB（不重复计入早先失败场景清理）；轻量文件在`full_vla_runs/`，测试配置在`config_snapshots/`。历史第12节中的运行路径现为已删除路径，证据以新归档为准。


## 14. 2026-10-11：正式训练准备与测试工程清理

**准备阶段已结束：用户确认后正式训练已启动，见第15节。** 本轮只执行 CPU 数据/索引预演、170项回归与 SSH 只读环境检查；没有新 GPU 训练或验证。batch16 的实际显存峰值仍需启动后观察，不能把历史 batch8 短测当作 batch16 验收。

- 保留一个正式 V-JEPA 2.1 工程，batch16 × 2卡 × GA4 = 128。245424 个训练 anchors，每卡每轮7670小批次；两轮15340小批次，恰好3835次更新。第一轮尾部跨GA继续，不额外多跑一次更新。
- 训练每轮末尾补齐16个样本，两轮共32个；与双重分片造成的大面积遗漏不同。两轮真实 prepared sampler 预演覆盖均100%，eval27738唯一样本，补齐6个。P2-T3尚未修复，action/WM eval会包含这6个重复项（约0.022%）。
- 数据集、1291/143个episode划分、keep、success、SARM与归一化配置均保持一致。重新计算 RA 的 delta_mean=0.07563053693035617、delta_std=0.0694071027470621，与旧统计一致。它们取决于训练数据，不取决于batch；动作加权分母则按新的128样本窗口动态求和；本轮同时修复诊断统计只反映rank0的问题，sample_count、action_valid_samples、sample_weight均值/零满比例与进度差均值均汇总rank×GA全窗口，真实双CPU rank对照通过。flow/SO3等其它辅助诊断仍可能为局部均值。chunk_size19是未来帧跨度，不是batch大小。P2-D1统计用全train帧的既有口径没有悄然改变。
- 模型初始化seed42；模型训练rank0/1种子42/43；sampler和划分种子同为42；eval独立100042/100043。设PYTHONHASHSEED42、FLASH_ATTENTION_DETERMINISTIC1和CUBLAS_WORKSPACE_CONFIG。尚未重做GPU数值对照，P2-T6不宣称闭合。
- predictor选corrected RoPE，从头初始化且参与训练；预训练Qwen参与训练，预训练V-JEPA encoder冻结。按用户最新要求每700步保存及3835步最终保存，取消保留最近5份的限制；共6份全部保留、预计约198.6GiB；每1918步评估并在3835结束时评估完整验证集。
- 新增固定输入清单：数据表/元数据/SARM/keep/success内容SHA256、视频size/mtime清单及已审查配置/源码SHA256。启动前再次核对；这不是完整视频内容哈希，也不替代P1-T2的通用checkpoint恢复契约。本次is_resume=false，沿用原数据开始新训练。
- 用户本次明确要求删除测试工程及相关日志，因此清理了6个旧vjepa21工程、历史测试输出归档中的原始日志/运行副本/中间checkpoint元数据。仅保留轻量审查结论、数据身份基线与清理清单；第10–13节中的历史运行/日志路径可能已删除，不能当作可直接重跑入口。原始数据、预训练权重、无关旧实验和受保护迁移文档未改。

正式配置、检查报告与清理清单见 [当前工程](../workspace/piper_elevator_vjepa21_384_h2_state512_corrected_bs16_ga4_2ep_2gpu01_20261011/README.md)。W&B仍由联网服务器转发，仅上传约定6项指标。H200 tmux训练和联网relay脚本均已准备，等待用户确认后才执行。


2026-10-11 SARM文档补充：已对照`VLA-dataset-Tools/sarm/docs/SARM_END_TO_END_PIPELINE.md`第13.2节。其32帧/0.13配置使用kappa≈mu的启发式。本工程真实跨度19帧，全train帧mu≈0.07563；batch变化不要求调整kappa。当前仍为0.09（校准帧满权重39.76%）；按文档启发式的候选0.08对应47.58%。此比较仅解释超参数含义，不构成模型效果验证，也不改变P2-D1统计集合。保存规则按用户最终要求改为每700步及结束时保存，取消保留最近5份的限制。


2026-10-11用户已明确确认正式训练启动；最终kappa=0.08，W&B项目`VLA-JEPA2_1-Piper-EEPose`。启动使用经检查的双卡tmux脚本，数据身份与源码清单锁定；进度与成败以正式输出的train_status.json/training_progress.json为准，前文“等待确认”是准备阶段历史记录。


## 15. 2026-10-11：正式训练已启动

北京时间14:45通过SSH在H200的tmux会话`vjepa21_formal_20261011`启动；GPU0/1、batch16、GA4、3835步。kappa0.08，W&B项目`VLA-JEPA2_1-Piper-EEPose`。每700步及3835最终保存，取消数量轮换，共6份正式断点。

初始10步已验证：action/WM/subtask loss均有限，实际global sample_count=128、action_valid_samples=128。当前GPU每卡显存约75GiB；这不是整个训练周期峰值或最终收敛验收。W&B转发首次后台进程未驻留，改为nohup+setsid后持续运行；API已查询到第10步远端指标及正确的kappa/project。转发只上传约定6项，eval两项在1918步首次评估后产生。

[在线训练曲线](https://wandb.ai/JANJAN-VLA/VLA-JEPA2_1-Piper-EEPose/runs/597457a2bddbdd3db675)。正式工程`launch_status.json`保存启动验证，运行目录train_status.json与training_progress.json为实时状态。未宣称本次已完成两轮、正式700步保存或完整评估；既有未闭合问题继续保留。


## 16. 2026-10-12：正式训练完成、权重导出与W&B核验

训练进程退出码0，2026-10-12 00:49:35完成3835步/两轮，最终断点数据游标通过supervisor检查；700/1400/2100/2800/3500/3835六份DeepSpeed断点完整保留。训练结束前完整eval产生27738个去重subtask样本，action/WM口径仍含既知6个padding样本（P2-T3）。最终eval/action_loss_unweighted=0.01160016，eval/subtask_macro_f1=0.96119246；不是机械臂实际任务成功率。

本次训练配置关闭了export_deployment_checkpoints和save_final_model，所以原输出只有DeepSpeed训练断点，不能直接交给接受flat state_dict的现有推理loader。已从最终ZeRO-2的完整module导出`checkpoints/steps_3835_pytorch_model.pt`，约5.17GiB；1647个tensor逐项相等且有限，corrected RoPE标记保留。经SSH在H200通过现有baseframework.from_pretrained严格加载，真实eval单样本推理返回有限[1,7,9]动作及[1,3]subtask logits。未启动网络服务或连接机器人；保留原checkpoint，清理验证临时日志。

W&B在线API逐项对照：本地386条指标与远端386条一致，缺失0、差异0，含3835步最终train/eval，远端状态finished。完整终端training.log仍保存在本地；只上传约定六个metric。正式run下保存`wandb_completion_verification.json`、`final_weight_export.json`、`final_weight_inference_verification.json`与`INFERENCE_WEIGHTS.md`。
