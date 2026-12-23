# 模型与损失独立审查（2026-10-10）

范围：当前 all384/H2/state512 训练配置；VLA_JEPA、Qwen 接口、JEPA adapter/predictor、DiT、共享 state/subtask、mask、Rot6D 与归一化。只读生产代码；新增的仅本报告与 CPU 复现材料。未运行 GPU，也不把已有单元测试通过视为架构正确性的证明。部署问题按用户要求暂不展开。

**结论：本分工未确认当前训练配置存在 P0/P1 阻断。发现三个有 CPU 实证的 P2 数值/实现问题及一个 P2 设计验证风险。** 当前数据的影响与合成触发条件分别记录，不能用合成极端例子断言现有模型已失效。

复现：在仓库根目录执行 `python docs/audit_20261010/repro_model_numerics.py`；结果为 `model_numerics_raw.json`。脚本 AST 提取真实生产函数，在 CPU 上执行，不加载模型权重。另进行了本地预训练 safetensors 的末层 LayerNorm 参数只读统计。

## M1 · P2 · FP32 reduction 前 action/flow 算术已被 BF16 量化

**触发条件：** 当前 BF16 Qwen/DeepSpeed 训练。`starVLA/model/framework/VLA_JEPA.py:353–357` 尽管进入 `autocast(dtype=float32)`，仍明确把 action 标签转换为 `last_hidden.dtype`。`starVLA/model/modules/action_model/GR00T_ActionHeader.py:414–424` 按标签 dtype 生成噪声、时间、混合轨迹和 velocity；`:454` 在原 dtype 中先减、平方及特征维均值，随后 `loss_utils.py:9–11` 才转 FP32。SO3 分支 `:462` 的 clean-action 重建也先发生在原 dtype。

**实证：** 固定预测 `[1.003,1.004,1.005]`、目标全 1，生产 reduction 的 BF16 路径 loss 为 `4.0769577e-5`，FP32 为 `1.6666556e-5`，相对 2.446 倍、绝对差约 `2.41e-5`。这是小残差数值差异，尚未证明真实任务退化。seed=9、一百万次时间采样，BF16 仅产生 257 个不同连续时间值；FP32 为 965752。当前 BF16 时间取到精确 0/1，并不等同于配置声明的 1000 桶有效连续采样。

**来源及限制：** 时间公式的 FP32 小负尾是继承问题：同实验 1469/1000000 次为负，最小约 `-0.0010001`；它不是本轮迁移新引入。NVIDIA 官方实现具有相同采样公式，但使用 `F.mse_loss` 计算残差；不能把官方公式存在直接等同于它适合本项目的 dtype 路径。[NVIDIA GR00T N1.5 源码](https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/n1.5-release/gr00t/model/action_head/flow_matching_action_head.py)

**建议：** action 标签、noise、连续 t、velocity、clean reconstruction 保留 FP32，只在网络入口转换；在残差运算前转预测为 FP32。时间边界需单独定义/验证，不能只改 dtype 后无意恢复负桶。用固定噪声比较 FP32/BF16 loss 与梯度，并报告真实批次绝对差，不以 toy 相对倍数替代任务证据。

## M2 · P2 · SO3 统计量 buffer 会随 DeepSpeed 转 BF16

**触发条件：** SO3 打开、在 prepare 前绑定统计量且 DeepSpeed 开 BF16。`GR00T_ActionHeader.py:311–337` 将统计量注册成浮点 buffer；`:344–345` 使用时再转 FP32，无法恢复先前丢失的小数。训练在 prepare 前配置统计量；已安装 DeepSpeed `runtime/engine.py:1242–1254` 调用 `self.module.bfloat16()`。PyTorch 明确该调用也会转换浮点 buffers。[PyTorch Module.bfloat16](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.bfloat16)

**当前数据：** 数据审查 agent 实测没有 range collapse；单独 stats 量化最大角度误差约 `0.0433°`，叠加 action BF16 最大约 `0.0767°`（详见数据审查 `data_audit_raw.json`）。因此本数据按 P2 精度风险处理，不宣称训练阻断。

**条件性实证：** 新数据若某 Rot6D 分量 min/max 为 `.9985/.999`，真实 configure/denormalize 函数先通过严格正范围检查，随后 `.bfloat16()` 使两者均为 1；该维反归一化梯度从 `.0002500117` 变成 0。配置时检查不足以防转换后的范围坍缩。

**建议：** 保留不受 module dtype 转换影响的 FP32 原始统计源，并在设备初始化后重建 FP32 tensor；或在 prepare 后恢复 FP32 buffers 并做显式 invariant 检查。增加分布式初始化后的 dtype/range/roundtrip 检查，勿仅检查初始化时 tensor dtype。

## M3 · P2 · predictor 中已知旧版 RoPE 频率扩展错误仍存在

**位置及触发：** `starVLA/model/modules/world_model/vj2_modules.py:26–55`，特别是 `:43–44`；当前 24×24 spatial grid 使用非零位置时触发。实现对频率使用 `repeat`，但向量按相邻分量配对旋转，因此不是正交旋转。代码本身已标注此兼容性问题，属于继承问题。

**实证：** seed=3、张量 `[2,8,24,42]`、位置 `0..23`，旋转后/前向量范数比为 `0.82689–1.11796`；最大范数差 `1.11553`。正确正交 RoPE 应保持范数。这证明算子性质错误，不证明现有已预训练 predictor 在任务上一定更差。[Meta 官方仓库 PR #15](https://github.com/facebookresearch/vjepa2/pull/15)

**建议：** 禁止为“修数学”直接破坏旧 predictor 的预训练兼容性。记录 legacy 选择；若要修，采用显式版本开关、新 predictor 初始化或匹配重训权重，做独立对照。

## M4 · P2 · WM 辅助任务的尺度与 action 语义仍缺实证验证（设计风险）

**位置：** `VLA_JEPA.py:198–205` 用 context-only encoder 和 full-clip teacher 的下一块做 raw L1；`:312–339` 把 Qwen 特殊 query hidden 作为 predictor 条件；`:340` 乘固定 WM 权重。`vjepa_encoder_adapter.py:95–101` 返回 encoder 的末层 learned-affine norm 输出，不另做参数无关归一化。

**事实：** 本地 checkpoint 的末层 LayerNorm gamma：2.0 均值 `3.00760`、std `1.02962`；2.1 均值 `2.17179`、std `0.16222`。这说明“末层有 LN”并不保证跨版本 raw latent 尺度相同；gamma 统计不是实际 batch feature RMS 的替代。现有 action query 只来自当前图像/指令的 Qwen hidden，并未输入执行过的数值动作；当前 state 在 Qwen forward 后才进入 action/subtask。因此不能把这条支路直接解释成 action-intervention world model。

Meta 官方 DROID 训练为逐帧重复构造 encoder 输入，可选归一化 teacher/pred，并把实际动作、状态等传入 predictor。当前 full-clip teacher 及 query 条件是另一种辅助任务；不要求为了“官方一致”直接改成另一架构。[Meta V-JEPA2 DROID 训练源码](https://raw.githubusercontent.com/facebookresearch/vjepa2/main/app/vjepa_droid/train.py)

**建议：** 记录两版本真实有效 target RMS/std、WM/FM 梯度范数/夹角；做 WM-off、条件 query zero/shuffle 与目标归一化的受控对照，再确定权重及语义。当前没有性能实验，不能把该设计风险写成已证实的训练错误。

## 复核后未升级为缺陷的项目

- 当前固定四帧、tubelet=2 的 context-only 两帧与 full teacher 四帧隔离成立；teacher 的未来信息仅进入 detached target。predictor 输出以源时间位置表示“下一步”并不自动构成位置错位，官方 AC 也做移位监督。若扩展多对 temporal blocks 需重审，不能照搬此结论。
- BV 融合保留样本身份；无效 video 在 teacher 前 sanitize，pair validity 当前要求所有 views/frames 有效；action invalid target 在时序 DiT 前被置固定值。当前实现未发现由这些路径引起的新确定性泄漏。
- state encoder 只在 action_model 注册，当前 state B 次编码后 features 重复给多次 flow；subtask 与 action 共用未 detach 的图。新增 state-aware LN/head dtype 路径未发现新的 BF16 冲突。
- SO3 用 `1-cos(theta)` 作为辅助损失而非 `theta` 本身；这是有界、单调的旋转误差 surrogate，不应仅因函数命名包含 geodesic 就认定实现错误。
- adapter.encode 无条件 no_grad 与当前冻结配置一致；未来允许解冻时需要显式契约，否则会出现参数标记可训练但无梯度。属于非当前配置风险。

上述结论只覆盖代码、CPU 数值复现及 checkpoint 参数检查；不替代真实训练曲线、数据分布审查或受控任务成功率评估。本轮未修改生产代码。
