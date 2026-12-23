# VLA-JEPA 模型图解

> 历史教学资料：本文与配套 HTML/图片解释原论文模型，不代表当前 H2、384 letterbox 和 state512 架构。当前实现见 [文档导航](../README.md)。

## 论文信息

- 论文：[VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model](https://arxiv.org/abs/2602.10098)
- 代码：[ginwind/VLA-JEPA](https://github.com/ginwind/VLA-JEPA)
- 风格：中文 sketchnote
- 页数：6
- 完整笔记：[VLA_JEPA_MODEL_COMIC_NOTES.html](VLA_JEPA_MODEL_COMIC_NOTES.html)

## 第 1 页：四位角色

![四位角色](assets/01-characters.png)

Qwen3-VL 是学生，冻结的 V-JEPA2 是 target encoder，world predictor 学习未来 latent state，Flow Matching action head 生成动作块。

## 第 2 页：机器人数据训练流

![训练数据流](assets/02-training-flow.png)

当前双相机图像与文本进入 Qwen3-VL；8 帧双相机视频进入冻结 V-JEPA2；机器人 state 与真实 action 监督 action head。

## 第 3 页：防止未来信息泄漏

![防止信息泄漏](assets/03-leakage-free.png)

未来视频只用于构造 target latent state，不进入 Qwen3-VL 的学生输入。

## 第 4 页：两个训练损失

![两个损失](assets/04-two-losses.png)

状态对齐损失让模型理解世界变化，Flow Matching 损失让 action head 学会执行连续动作。

## 第 5 页：EMA 的位置

![EMA](assets/05-ema.png)

EMA 属于 V-JEPA2 原始预训练。当前 VLA-JEPA 使用固定的最终 V-JEPA2 encoder，不执行 EMA 更新。

## 第 6 页：训练与推理

![训练与推理](assets/06-inference.png)

机器人推理时只使用 Qwen3-VL 和 action head，不调用 V-JEPA2、world predictor 或未来视频。

## 三个核心结论

1. target encoder 是独立的 V-JEPA2，不是 Qwen3-VL。
2. 训练 Qwen3-VL、world predictor 和 action head，冻结 V-JEPA2。
3. VLA-JEPA 仍包含行为克隆，但增加了 latent world-model supervision。
