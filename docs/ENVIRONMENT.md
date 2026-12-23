# 最小训练环境

## 安装顺序

| 步骤 | 内容 |
| --- | --- |
| 1 | Linux x86_64、Python 3.11，独立 conda / venv |
| 2 | FFmpeg、Torch 2.7.1 与 torchvision 0.22.1；CUDA wheel 由驱动兼容性决定 |
| 3 | `python -m pip install -r requirements.txt` |
| 4 | CUDA toolkit / `nvcc`、C++ 编译器、ninja，再安装 `flash-attn==2.8.3.post1 --no-build-isolation` |

具体命令与主要包版本见[README](../README.md#环境安装)。当前 Qwen 包装器使用 FlashAttention 2，不能仅通过不安装该包切换到其他 attention 后端。

## 依赖取舍

| 分类 | 选择 |
| --- | --- |
| 核心版本 | Transformers 4.57.1 + LeRobot 0.4.4 + HF Hub 0.35.3，按公开发行包约束组合 |
| 数据读取 | PyArrow 22、PyAV 15；保留 decord，当前数据注册模块会导入它 |
| 配置 / 记录 | OmegaConf、PyYAML、W&B；关闭上传时训练器仍导入 W&B |
| 不加入基础清单 | YOLO、机械臂 SDK、Pinocchio、Matplotlib、pytest、模拟器、额外 benchmark 工具 |
| 仅同步通信 | `websockets==15.0.1 msgpack==1.1.2`，按需安装 |
| 绘图 | `matplotlib`，仅重新生成 README 模型图时需要 |

“最小”指本项目使用的训练路径，不是安装后仅有这些包；pip 仍会安装 LeRobot 等发行包声明的间接依赖。没有修改现有训练 conda 环境。

## 已完成的检查

| 检查 | 范围 |
| --- | --- |
| PyPI 依赖解析 | 对固定列表执行 `pip install --dry-run --ignore-installed`，解析成功 |
| 隔离版本覆盖 | 在临时 venv 内覆盖 Transformers / Hub / tokenizers / LeRobot；其余底层包复用现有环境 |
| CPU 导入 | VLA-JEPA、数据加载器、Borong 同步 server / client 与导出工具 |
| 真实数据 | LeRobot 0.4.4 + PyAV 读取 338 帧 episode，第 220 帧双图和六轴 state |
| Borong 同步回归 | 仅公开文件的检出副本上，286 项 CPU 测试通过；保留两条既有 SciPy 数值警告 |
| 尚未验证 | 完全空白环境的整套安装、FlashAttention 重新编译、此版本组合的 GPU 训练与真机执行 |

不应把 CPU 导入成功解读为已完成整轮 GPU 复现。[PyTorch CUDA 版本表](https://pytorch.org/get-started/previous-versions/)与各包的官方安装约束仍需按目标机器核对。
