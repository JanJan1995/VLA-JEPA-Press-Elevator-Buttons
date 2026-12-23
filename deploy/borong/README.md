# Borong H7 同步推理参考

| 范围 | 说明 |
| --- | --- |
| 模型 | H7，5 维绝对关节位置，3 阶段，`rtc_training_max_delay=0` |
| 关节 | 输入 / 输出 J1–J4、J6，弧度；物理 J5 固定 0 |
| 流程 | 采集 → 同步请求 → 执行动作 → 再采集 |
| 权重 | 已导出的平坦 PT；服务端不直接读取 DeepSpeed 训练断点 |
| 校验 | 配置兼容摘要、归一化统计与实际权重身份 |
| 控制 | 沿用已有 SDK / MIT 控制、HOME、限位、键盘和判灯逻辑 |

此参考不能直接加载公开训练模板的 H16 RTC 权重。此轮只整理依赖，不改变 H7 的模型契约或控制行为。

## 文件

| 文件 | 用途 |
| --- | --- |
| `server.py` / `policy.py` | 严格加载模型、状态归一化、同步动作推理 |
| `client.py` / `runtime.py` | 网络客户端与任务循环 |
| `sdk_adapter.py` / `control.py` | 厂商 SDK 和电机控制适配 |
| `config.server.json` | 服务端 PT、GPU、端口和 seed |
| `config.mc509.json` | SDK、相机、HOME、限位与任务配置 |
| `training_reference/` | H7 配置及归一化校验基线，需与自己的训练产物同步 |
| `checkpoint.py` | CPU 导出 PT；保留配置与统计 |
| `task_rng.py` / `transport.py` / `msgpack_numpy.py` | 本目录自包含的随机数与通信工具 |

现有 JSON 是原硬件实例配置，使用前替换路径和模型身份；厂商 SDK、校准文件与任务权重需自行提供。请保持协议和校验，勿通过删除检查强行加载不匹配权重。

## 导出与运行

```bash
# 从完整 ZeRO-2 module 断点导出，不支持直接拼接 ZeRO-3 / 模型并行分片。
python -m deploy.borong.checkpoint --checkpoint /path/to/steps_N --output /path/to/new_bundle

# 编辑自己的 server.json，再启动服务；默认仅监听 loopback。
python -m deploy.borong.server --config /path/to/server.json

# 客户端先检查自己的配置，再执行；--execute 会实际操作机械臂。
python -m deploy.borong.runtime --config /path/to/client.json --check
python -m deploy.borong.runtime --config /path/to/client.json --execute --target-floor 24
```

| 键 | 行为 |
| --- | --- |
| `s` | 开始 / 暂停 / 恢复 |
| `h` | 清空待执行动作并回 HOME |
| `+` / `-` | 调节任务速度 |
| `q` | 退出；失能前需托稳机械臂 |

服务端使用训练环境，并安装 `websockets==15.0.1 msgpack==1.1.2`。客户端的 SDK、相机与可选 YOLO 依赖以实际硬件环境为准；不要求在工控机安装整个训练栈。服务只应经受控网络或 SSH 隧道访问。
