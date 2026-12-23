# VLA-JEPA · Press Elevator Buttons

基于 [VLA-JEPA](https://github.com/ginwind/VLA-JEPA) 与 [starVLA](https://github.com/starVLA/starVLA) 的电梯按钮操作项目。公开内容聚焦 **模型训练 + Borong H7 同步推理参考**。

[模型结构](#模型结构) · [训练权重](#训练权重) · [环境安装](#环境安装) · [数据示例](#数据与标注示例) · [训练配置](#训练配置) · [同步推理](#同步推理参考)

## 模型结构

![Model architecture](assets/vla_jepa_elevator_architecture.svg)

| 改动 | 当前实现 |
| --- | --- |
| 世界模型 | V-JEPA 2.1 / 384，encoder 冻结；corrected RoPE predictor 从头训练 |
| 关节策略 | 双相机 + prompt + 当前关节状态 → Flow Matching 动作序列 |
| 阶段分类 | Qwen 阶段 hidden + 共享 state embedding → 512 维 MLP → 阶段概率 |
| 动作条件 | 阶段 hidden 参与动作生成；不使用真实阶段标签或分类概率作为动作条件 |
| Trained RTC | 随机干净前缀 K=0…5；只对待预测后缀计算 FM loss |
| RA-BC | 根据进度变化加权动作 loss；尾帧虚拟补齐后重算进度与 kappa |

Qwen、predictor、动作专家和阶段头可训练。图中世界模型分支仅用于训练；推理不执行该分支。每个动作窗口输出一组阶段概率，而非每个 action step 一组。

### 分支

| 分支 | 内容 |
| --- | --- |
| `main` | 关节空间训练、H16 trained RTC、RA-BC 尾部补齐和 H7 同步推理参考 |
| [`EE-SPACE`](https://github.com/JanJan1995/VLA-JEPA-Press-Elevator-Buttons/tree/EE-SPACE) | 历史 EE 空间参考：V-JEPA 2.1、9D 位姿表示、H7 |

本项目使用 Borong 六轴机械臂：预测 **J1–J4、J6**，J5 固定为 0，共五个有效动作自由度。

## 训练权重

| 必需权重 | 下载地址 | 配置字段 |
| --- | --- | --- |
| Qwen3-VL-2B-Instruct | [Qwen / Hugging Face](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | `framework.qwenvl.base_vlm` |
| V-JEPA 2.1 ViT-L / 384 | [Dev-Jahn / Hugging Face](https://huggingface.co/Dev-Jahn/vjepa2.1-vitl-fpc64-384) | `framework.vj2_model.base_encoder` |

下载完整目录，包括配置、processor / tokenizer 和模型代码。V-JEPA 使用社区 HF 移植版，revision 固定为 `712c91d96b561e658385aac4ec52942e5b7fcaa6`，详见[来源锁定文件](starVLA/config/pretrained/vjepa_sources.lock.json)。任务权重不随仓库分发。

## 环境安装

推荐 Linux x86_64、Python 3.11。核心依赖使用兼容的公开发行版；安装清单见 [requirements.txt](requirements.txt)。

| Python 包 | 固定版本 | 用途 |
| --- | --- | --- |
| torch / torchvision | 2.7.1 / 0.22.1 | 模型计算、图像处理 |
| transformers | 4.57.1 | Qwen3-VL 与预训练模型接口 |
| lerobot | 0.4.4 | LeRobot v3 数据读取 |
| accelerate / deepspeed | 1.12.0 / 0.16.9 | 训练启动、梯度累积、ZeRO-2 |
| diffusers | 0.35.2 | DiT / Flow Matching 组件 |
| numpy / pyarrow / av | 2.2.6 / 22.0.0 / 15.1.0 | 数值、Parquet、视频读取 |
| flash-attn | 2.8.3.post1 | 当前 Qwen 实现使用 FlashAttention 2；单独编译安装 |

```bash
conda create -n vla-jepa-public python=3.11 -y
conda activate vla-jepa-public
conda install -c conda-forge ffmpeg -y
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install packaging ninja wheel setuptools==80.9.0
python -m pip install flash-attn==2.8.3.post1 --no-build-isolation
```

CUDA wheel 组合参考 [PyTorch 官方安装表](https://pytorch.org/get-started/previous-versions/)。编译 FlashAttention 还需要匹配的 CUDA toolkit / `nvcc` 和 C++ 编译器。[环境说明](docs/ENVIRONMENT.md)记录验证范围与可选依赖；不要混用本机 editable 包的版本快照。

## 数据与标注示例

以下图片来自同一条真实示教：**24F，episode 0，第 220 帧，7.333 秒**。原图 640 × 480，训练时统一 letterbox 至 384 × 384。[帧来源](assets/examples/source.json)

| Global：面板与机械臂全局视角 | Wrist：腕部与推杆视角 |
| --- | --- |
| ![Global camera](assets/examples/borong_ep000_frame220_global.png) | ![Wrist camera](assets/examples/borong_ep000_frame220_wrist.png) |

> Press the button for the 24th floor, located at the bottom of the left column, below 25th floor.

该 episode 共 **338 帧**，人工边界 **b1=144、b2=235**；下表帧号从 0 开始。

| 阶段 | 原始帧范围 | `stage_dense` |
| --- | --- | --- |
| Phase 1 | 0–143 | 0 |
| Phase 2 | 144–234 | 1 |
| Phase 3 | 235–337 | 2 |

| 训练样本构造 | 此例的结果 |
| --- | --- |
| 当前输入 | 第 220 帧双图、关节状态、24F prompt |
| H16 动作目标 | 未来 observation 的第 221、224、227、…、266 帧，选 J1–J4/J6 |
| 阶段投票窗口 | 第 221–266 帧全部 46 帧：Phase 2 有 14 帧，Phase 3 有 32 帧 |
| 窗口阶段标签 | **Phase 3**；描述未来片段主要阶段，不是当前帧阶段 |
| 进度 | 节点 `[0,144,235,337]` 对应 `[0,0.411158,0.722329,1]`，节点间线性插值；比例来自模板配置 |
| 开启 RA-BC 尾部补齐 | N=1+(16−1)×3=46；虚拟帧 338–383 复制第 337 帧，进度终点移到 383 |
| 最后一个原始训练起点 | t=337：16 个未来目标均为末帧姿态，参与 FM loss；RTC 已知前缀除外 |

准备 LeRobot v3 数据、阶段 / 进度 Parquet 和边界 CSV，字段见[训练模板](workspace/template/README.md)。各文件的 `index / episode_index / frame_index` 必须对齐。此例采用边界生成的进度，不需要 SARM 网络；有序标签也不保证模型预测永不回退。

## 训练配置

```bash
cp -r workspace/template workspace/my_experiment
# 编辑 train.yaml：数据、标注、预训练模型、输出目录与 GPU
bash workspace/my_experiment/train.sh             # 只检查和计算统计
bash workspace/my_experiment/train.sh --execute   # 确认参数后启动
```

| 参数 | 模板默认值 |
| --- | --- |
| 数据划分 / epoch | 全部 episode 训练，无验证集 / 5 |
| 每卡 batch / GA / 总 batch | 32 / 8 / 256（单卡） |
| Action horizon / offset / stride | 16 / 1 / 3；最远目标 46/30 ≈ 1.53 秒 |
| RTC 最大前缀 / FM 训练重采样 | 5 / 4 |
| FM 推理积分步数 | 4 |
| 学习率：Qwen / action / base | 3e-6 / 3e-5 / 1e-5 |
| RA-BC / kappa | 开启 / 按保留训练起点自动统计 |
| 末帧复制 / 新增训练起点 | 自动 46 帧 / 不新增 |
| world model / phase loss 系数 | 0.1 / 0.1 |
| Checkpoint 间隔 / W&B | 700 optimizer steps / 默认关闭 |

模板保留原集群主机检查；在其他服务器使用前应适配 `train.sh` 的主机条件。无独立验证集时，不能只凭训练 loss 选择泛化最好的权重。

## 同步推理参考

只发布 [deploy/borong](deploy/borong/README.md) 这一套同步 server / client；异步控制实现不在当前发布树内。

| 项目 | 参考行为 |
| --- | --- |
| 权重兼容 | **H7、5 维关节、3 阶段、非 RTC**；不能直接加载上述 H16 RTC 权重 |
| 服务端 | 合并后的 PT + 配套训练配置 / 归一化统计；请求串行执行 |
| 客户端 | 采集 → 请求 → 执行 → 再采集；复用现有控制行为 |
| 使用前配置 | 权重身份、设备路径、厂商 SDK、相机、HOME 和关节限位 |
| 接口与命令 | [Borong 同步部署说明](deploy/borong/README.md) |

H16 是训练模板，H7 是既有同步推理参考，两者的作用不同。若自行训练 H7，需要同步修改 horizon、关闭 RTC，并重新计算统计和更新部署校验基线。

## 代码与参考

| 目录 | 内容 |
| --- | --- |
| `starVLA/` | 模型、数据加载、训练 |
| `workspace/template/` | 唯一公开的训练工程模板 |
| `deploy/borong/` | Borong H7 同步服务与客户端 |
| `docs/` | [训练、环境与产物说明](docs/README.md) |
| `assets/` | 模型结构图与真实双相机样例 |

源码参考：[VLA-JEPA](https://github.com/ginwind/VLA-JEPA) · [starVLA](https://github.com/starVLA/starVLA) · [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [V-JEPA](https://github.com/facebookresearch/vjepa2) · [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) · [LeRobot](https://github.com/huggingface/lerobot)。保留各组件原有版权声明。

方法引用：[VLA-JEPA 原论文](https://arxiv.org/abs/2602.10098)、[Training-Time Action Conditioning](https://arxiv.org/abs/2512.05964)。本项目的训练与工程适配请同时引用此仓库。
