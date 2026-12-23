# 2026-10-10：训练正确性修复与独立 RoPE 版本

本次范围是 P2-T1/T2/T4，随后独立处理 P2-M3。完整验证与清理证据归档在 `output/p0p1_validation/training_contract_20261010/`。GPU只通过SSH在H200 GPU0/1执行；使用conda `vla-jepa`。

## 训练目标与累积窗口

每次更新先取齐GA个CPU小批次，不保留多个模型计算图。动作目标使用整个rank×GA窗口的加权分子/有效权重和；WM使用有效时序对分子/分母；分类使用样本总数。每micro反传贡献乘world_size×GA，抵消DeepSpeed的GA缩放和分布式梯度平均。三个主loss日志对整个窗口跨rank聚合；辅助诊断仍可能为局部均值。所有动作权重或WM有效对为0时保持可反传的零。

累积跨epoch继续，不丢掉尾部数据：关闭Accelerate的sync_with_dataloader，在下一epoch补足GA4。历史验证配置每个优化器更新为8×2×4=64个样本；2026-10-11正式配置为16×2×4=128个样本；训练集不整除batch时的sampler补齐语义没有改变。只允许在完整累积窗口结束后保存/评估。

## 数据位置和优化器恢复

断点记录epoch、批次游标、总消费microbatch数，校验world size、GA、每卡batch、data seed、数据/loader长度。恢复使用SeedableRandomSampler.set_epoch与skip_first_batches；读数据不消耗模型Python/NumPy/Torch CPU/CUDA RNG。当前支持无随机增强的确定性LeRobot v3；随机增强或其它loader不能假装满足此契约。

新增训练语义标记 `global_window_v1_cross_epoch`。旧断点缺少游标或使用旧局部均值目标时拒绝严格resume；允许明确的、版本兼容的权重warm-start。这个游标合同不替代P1-T2的完整数据快照、SARM/keep内容身份等合同，P1-T2仍待完善。

完整VLA验收额外发现：YAML键排序可改变旧优化器group次序并使DeepSpeed分片恢复失败。现按模块名确定group顺序，base最后；重叠/共享参数组显式拒绝。断点还保存有序参数名、形状、group名、初始LR、betas、eps、weight_decay；不匹配时在加载分片前拒绝。

## 独立 M3：predictor RoPE

旧实现用repeat拼接频率，但旋转向量按相邻两个分量配对，导致同一旋转对的频率不一致。`corrected`改用repeat_interleave(2)，测试逐对旋转和范数保持。[Meta官方PR #15](https://github.com/facebookresearch/vjepa2/pull/15)同样明确指出修正会破坏旧预训练行为兼容性。

- 缺省`rope_version: legacy`：逐操作保持旧行为，旧checkpoint键集合不变。
- 显式`rope_version: corrected`：修正配对，持久保存uint8版本标记。
- 全模型、predictor与嵌套模块warm-start均拒绝跨版本；strict=False也不能绕过predictor版本检查。
- 当前修正版正式配置为[train.yaml](../workspace/piper_elevator_vjepa21_384_h2_state512_corrected_bs16_ga4_2ep_2gpu01_20261011/train.yaml)，旧10步测试配方已清理。predictor从头初始化；Qwen/JEPA仍预训练。后续只能加载corrected版本predictor，不能声称旧权重直接等价迁移。

这修复的是实现语义，不证明修正版比训练过的legacy predictor效果更好；比较模型质量需要独立实验。

## 验证范围

CPU完整回归162项通过。真实H200双卡小模型FP32/SGDmomentum验证：GA4跨每轮3个小批次，完整全局拼接参考参数误差最多1.49e-8，恢复后的数据/RNG/参数完全一致；零动作权重、零WM监督均通过。该小模型恢复在同进程完成，因此另做完整VLA/BF16独立进程的连续3步和第2步恢复至第3步，以及独立corrected predictor两步验证。最终结果见归档摘要和BLOCKERS。

最终完整VLA结果：两rank恢复后4批样本与连续运行完全相同，三项step3loss绝对差均为0；参数最大绝对差2.44140625e-4，552/1646个tensor非逐位一致。实际日志证实FP32 master恢复已启用，优化器抽样也有微差；尚未隔离到具体非确定性来源，列为P2-T6观察项。corrected两步完成、权重全部有限、版本标记与两份optimizer分片验证通过。

本轮测试训练输出目录、临时工程和中间checkpoint全部删除；配置快照、日志、指标及验证结论保留在归档。此前10-step输出也已归档删除，`vla_jepa_runs`空父目录已删除，之后启动会自动重建。原始数据集和预训练模型未改。


2026-10-11：用户要求清理多余测试工程和相关日志，历史原始日志、测试运行副本及中间元数据已删除；本文件以上日志保留说明仅指当时状态。当前仅保留轻量结论/清理清单与正式工程中的数据身份基线。新增独立评估RNG隔离，CPU回归170项通过；正式batch16/two-epoch尚未启动。详情见[当前问题清单](BLOCKERS.md)第14节。
