# 训练产物与 PT 导出

## 产物速查

| 文件 / 目录 | 内容 | 推理 / 续训 |
| --- | --- | --- |
| `config.yaml` | 此次模型、数据和训练配置 | 两者都需要 |
| `dataset_statistics.json` | 状态与动作归一化统计 | 必须与权重配套 |
| `checkpoints/steps_N/` | 完整训练断点 | 用于恢复训练 |
| `pytorch_model.pt` | 平坦模型参数字典 | 用于推理，不含完整训练现场 |
| `dataset_split.json` / `temporal_sampling.json` | 划分与时间采样约定 | 数据追溯 |
| `sample_weighting_statistics.json` | RA-BC 统计 | 复核权重口径 |
| `encoder_provenance.json` | Encoder 来源身份 | 来源与恢复检查 |
| `metrics.jsonl` / `training.log` / `wandb/` | 曲线、过程与离线记录 | 本地保留，不上传 Git |

`N` 是 optimizer update 次数。最后一个 checkpoint 不自动等于效果最好的 checkpoint。

## DeepSpeed ZeRO-2 断点

双进程训练的典型文件如下；具体文件取决于配置与库版本。

| 文件 | 解释 |
| --- | --- |
| `pytorch_model/mp_rank_00_model_states.pt` | 模型状态容器；ZeRO-2 完整 `module` 包含模型参数 |
| `pytorch_model/*rank_0*_optim_states.pt` | 第 0 个 ZeRO 数据并行分片的优化器状态 |
| `pytorch_model/*rank_1*_optim_states.pt` | 第 1 个 ZeRO 数据并行分片的优化器状态 |
| `random_states_0.pkl` / `random_states_1.pkl` | 各进程的随机数状态 |
| `custom_checkpoint_0.pkl` | 已注册对象，例如学习率调度器 |
| `trainer_state.json` | 更新次数、数据游标和训练契约 |
| `latest` | 当前断点内的 DeepSpeed 保存标签 |

`mp_rank_00` 表示模型并行 rank 0，不表示物理 GPU 0。完整续训需要优化器、调度器、随机数和数据位置；仅加载 PT 属于权重初始化。

## 导出 PT

```bash
python -m deploy.borong.checkpoint \
  --checkpoint /path/to/run/checkpoints/steps_N \
  --output /path/to/new_export_bundle
```

| 行为 | 约定 |
| --- | --- |
| 输入 | 已完成保存、包含完整 module 的 ZeRO-2 断点，或平坦 PT |
| 输出 | 新目录下 `checkpoints/pytorch_model.pt`、配置、统计和导出清单 |
| 校验 | 导出前后 Tensor 逐项相等且有限 |
| 覆盖 | 输出目录必须不存在，不修改原断点 |
| 限制 | ZeRO-3 / 模型并行分片需要相应聚合工具，不能按此方式直接提取 |

通用导出成功不代表任意 client 均兼容。公开的 Borong 同步服务严格要求 H7、五维关节、三阶段、非 RTC，并检查部署基线；H16 RTC 权重不能直接用于该参考服务。预训练模型目录 / tokenizer / processor 仍需按配置准备。
