# Piper EE-pose Client 逻辑梳理与简化计划

创建：2026-08-25

## 1. 文档目的

本文梳理当前 Piper EE-pose 工控机 Client 的控制链路、状态机、限制与保护逻辑，作为后续简化实现的设计基线。

本文档同时记录简化方案与已完成的实施状态。修改先在 Server 侧验证，本轮不启动实机 Client。

后续 Client 简化的唯一实施顺序是：

1. 先修改 Server 上的源副本：

```text
/home/chenzijian/workspace/vla_jepa_wts/scripts/ee_pose
```

2. 在 Server 侧完成静态检查和无实机验证。
3. 再同步到工控机运行副本：

```text
/home/mc509/Workspace/VLA/v2_pi0.5/ee_pose
```

不应直接在工控机上单独修改后不回传，两份副本必须保持相同 SHA256。

主要文件：

```text
piper_client_ee_pose.py
piper_client_config_ee_pose.yaml
piper_client_ee_pose.sh
piper_ee_pose_adapter.py
piper_ee_pose_command_policy.py
piper_ee_pose_runtime.py
piper_task_completion.py
piper_ee_pose_utils.py
reliable_policy_client_ee_pose.py
```

## 2. 当前结论

简化前的 Client 能完成实机任务，但一个文件同时承担了键盘交互、WebSocket、相机采集、状态机、FK、动作调度、表示转换、保护策略、SDK 下发和调试记录，导致实验开关相互依赖。
目前已完成关节保护删除、pose adapter、command policy、runtime state machine、task-completion 接口拆分，
并已接入 wrist OpenCV 连续帧任务完成检测。

建议后续按以下原则简化：

1. 保留协议、shape、finite、SO(3) 投影等正确性检查。
2. 保留操作员 START、STOP、HOLD、QUIT 和断连处理。
3. 关节限制与 J4 guard 从主控制路径移除，而不是继续保留关闭状态的配置项。
4. workspace、位姿增量等笛卡尔策略放入独立、可插拔模块。
5. 连续 RPY 只负责“同一物理旋转的稳定表示”，不再同时承担多种保护职责。
6. 使用现有 JSONL 做无实机 replay，对比简化前后的 SDK command。

本轮不根据训练 action stride 额外改变 Client 的命令下发间隔。机械臂的运动强度优先由
Piper SDK 的 `ee_pose_speed_rate` 控制，与遥操时使用的 speed rate 对齐。该参数是 SDK 的速度百分比，
不是可直接设定的关节扭矩或电机功率；如果后续要做真正的功率/扭矩控制，需先确认 Piper SDK 的接口支持。

## 3. 模型与控制边界

当前模型输入和输出均为 9 维绝对 J6 EE pose：

```text
[XYZ(cm), Rot6D row 0, Rot6D row 1]
```

模型不输出：

- J1～J6 关节目标；
- 夹爪目标；
- Euler/RPY；
- IK 分支或冗余关节偏好。

Client 根据实测 J1～J6 做 FK 得到输入 EE state，并把模型 Rot6D 转成 Piper `EndPoseCtrl` 所需的 RPY。Piper 内部 IK 再把 EE pose 转成关节运动。

因此：

```text
模型末端姿态准确
  不等于
J4 轨迹唯一或连续
```

当机器人接近 ZYX Euler 奇异区，或同一个 EE pose 存在多个可达关节解时，`EndPoseCtrl` 可能切换 IK 分支。若必须直接约束 J4，需要使用带当前关节 seed/冗余目标的本地 IK，或把冗余变量加入策略输出；单纯提高 SO(3) rotation loss 不能保证 J4 不旋转。

## 4. 当前完整控制链路

```mermaid
stateDiagram-v2
    [*] --> HOLDING: Client 完成连接与初始化
    HOLDING --> HOMING: 启动时自动 HOME / 按 H
    HOMING --> HOLDING: HOME_COMPLETED

    HOLDING --> IDLE: 按 S / START
    IDLE --> INFERENCING: INFERENCE_STARTED
    INFERENCING --> EXECUTING: INFERENCE_SUCCEEDED
    EXECUTING --> SETTLING: CHUNK_COMPLETED
    SETTLING --> IDLE: SETTLING_COMPLETED

    IDLE --> HOLDING: TASK_COMPLETED / STOP / ERROR
    INFERENCING --> HOLDING: STOP / ERROR
    EXECUTING --> HOLDING: STOP / ERROR
    SETTLING --> HOLDING: STOP / ERROR
    HOMING --> HOLDING: STOP / ERROR

    IDLE --> HOMING: 按 H
    INFERENCING --> HOMING: 按 H
    EXECUTING --> HOMING: 按 H
    SETTLING --> HOMING: 按 H

    HOLDING --> SHUTDOWN: Q / Ctrl+C
    HOMING --> SHUTDOWN: Q / Ctrl+C
    IDLE --> SHUTDOWN: Q / Ctrl+C
    INFERENCING --> SHUTDOWN: Q / Ctrl+C
    EXECUTING --> SHUTDOWN: Q / Ctrl+C
    SETTLING --> SHUTDOWN: Q / Ctrl+C
    SHUTDOWN --> [*]
```

当前状态机由 `RuntimeState`、`RuntimeEvent` 和 `ClientStateMachine` 显式管理，共有 7 个状态：

1. `HOLDING`
   - 默认安全保持状态；不采集新数据供模型推理，也不执行未来 action。
   - action 队列已清空，Client 持续维持进入 HOLD 时记录的实测位置。
   - 启动 HOME 完成后停在这里；此时只需按一次 `S`，即可进入 `IDLE` 并开始策略循环。
2. `HOMING`
   - 唯一使用关节空间目标的流程。
   - Client 重复发送 YAML 中的 `idle_action`，直到满足 HOME 稳定条件；成功后进入 `HOLDING`，超时或异常也回到 `HOLDING`。
3. `IDLE`
   - 策略已经启动，但当前没有待执行的 action chunk；这里的 `IDLE` 不表示机械臂处于 HOME 位姿。
   - Client 采集 up/wrist 图像和实测关节，通过 FK 生成 9D EE state。
   - 在发出推理请求前调用任务完成检测器：未完成则进入 `INFERENCING`，完成则直接进入 `HOLDING`。
4. `INFERENCING`
   - observation 已发送给 Server，Client 正在等待 EE-pose action chunk。
   - 等待期间维持当前目标，并继续响应 STOP、HOME、QUIT 和推理超时。
   - 返回结果通过 metadata、seed、shape 和 finite 校验后进入 `EXECUTING`；失败则进入 `HOLDING`。
5. `EXECUTING`
   - 逐步执行 Server 返回的 action chunk。
   - 每个 9D EE-pose action 依次经过 command policy、Rot6D 到 SO(3)、连续 RPY 和 SDK count 转换，再通过 `EndPoseCtrl` 下发，并记录 JSONL。
   - action chunk 清空后进入 `SETTLING`。
6. `SETTLING`
   - 继续保持最后一条 EE 命令，等待机械臂完成当前运动。
   - `settle_time` 到达并重新观测后进入 `IDLE`，开始下一轮“观测—完成判断—推理”。
7. `SHUTDOWN`
   - `Q`、`Ctrl+C` 或控制循环清理时进入的终止状态。
   - Client 保持当前位置、关闭推理任务并断开资源；该状态不可再转回其他状态。

启动阶段：

```text
连接 Server 并校验 metadata
  -> 连接 Piper 和两路相机
  -> 自动 HOMING 到 idle_action
  -> HOLDING
  -> 按一次 S
  -> IDLE
```

正常策略循环：

```text
IDLE -> INFERENCING -> EXECUTING -> SETTLING -> IDLE -> ...
```

操作员和异常转移规则：

- 在 `HOLDING` 按 `S`：START，进入 `IDLE`。
- 策略运行时再次按 `S`：STOP，立即清空 action 队列并进入 `HOLDING`。
- 在任意非终止状态按 `H`：停止当前策略，进入 `HOMING`；HOME 完成后进入 `HOLDING`，不需要也不会自动开始推理。
- 按 `Q` 或 `Ctrl+C`：进入终止状态 `SHUTDOWN`。
- 断连、超时或执行异常：清空 action 队列并进入 `HOLDING`。
- 任务完成判断只在 `IDLE`、下一次 inference 之前执行。开启检测时，Client 直接从 wrist 相机额外读取 YAML 指定数量的连续新帧；这些检测帧不会发送给模型。若返回完成，当前 observation 也不会发送给模型，状态进入 `HOLDING`，并锁存 `task_completed=true`。
- `task_completed` 锁存后，后续误按 `S` 会被拒绝。状态机已经预留 `RESET_TASK` 事件，但当前键盘没有绑定重置按键；现阶段开始新任务需要重启 Client，后续接入任务完成模块时再设计显式 reset 流程。

当前部署 YAML 设置 `enable_task_completion_detection=true`、`task_completion_consecutive_frames=3`，
使用 `OpenCVIlluminatedButtonCompletionDetector`。只有连续 3 张新 wrist 帧都检测到足够大的橙色亮区，
才确认任务完成。关闭开关时才回退到始终返回未完成的 `DisabledTaskCompletionDetector`。

## 5. 当前配置的真实效果

2026-08-25 第一轮简化后的配置如下。

| 配置 | 当前值 | 实际作用 | 分类 |
| --- | ---: | --- | --- |
| `enable_workspace_limits` | `true` | 将 XYZ clamp 到训练工作空间附近 | 笛卡尔保护，开启 |
| `enable_pose_delta_limit` | `true` | 只限制单步 XYZ，不检查或修改姿态 | 笛卡尔保护，开启 |
| `max_translation_delta_cm` | `10` | 单次目标最多移动 10 cm | 笛卡尔保护，开启 |
| `continuous_rpy_command_abs_limit_deg` | `180` | 只允许 SDK RPY 分量位于 ±180° | SDK 表示约束 |
| 连续 RPY | 固定开启 | 选择最接近参考值的等价 Euler 表达 | 表示正确性，无 enable 开关 |
| `require_home_before_first_start` | `true` | Client 启动后自动 HOME，完成后在 idle_action HOLD | 启动策略 |
| `ee_pose_speed_rate` | `25` | Piper `EndPoseCtrl` 的 SDK 速度百分比 | 运动强度 |
| `enable_task_completion_detection` | `true` | 在下一次 inference 前启用 wrist OpenCV 完成检测 | 任务状态判断，开启 |
| `task_completion_consecutive_frames` | `3` | 连续 3 张新 wrist 帧均为阳性才确认完成 | 时序去抖 |
| `idle_start_warning_*` | 开启 | 记录启动位姿与 HOME 参考的偏差 | 可观测性 |

需要特别区分：

- `max_relative_target`、J4 guard 及相关变量已从 EE-pose Client 和 YAML 删除；
- workspace 与位姿 delta 是 EE 笛卡尔保护；
- Rot6D 投影和等价 RPY 选择是表示转换正确性；
- HOLD、STOP、断连清理是操作状态，不属于模型动作限制；
- 实测关节仍用于 FK、HOME 和诊断日志，但不作为 EE-pose policy action 或关节保护输入；
- Piper 固件内部的物理限制不由这份 Python Client 控制。

## 6. 2026-08-25 实机日志暴露的问题

本次共检查 7 次 Client JSONL，覆盖 24F、25F、29F、30F、31F、33F 等测试。

### 6.1 J4 变化更像 IK 分支问题

各次运行的 J4 全程范围约为 15°～70°。最大相邻 J4 变化约为 8°～48°，除一组外都发生在新 inference chunk 的第 0 步。

这些大幅 J4 变化发生时：

- 模型目标与实测 EE 的 SO(3) 差通常只有约 0.5°～2.9°；
- command pitch 约为 84°～89°，非常靠近 ZYX Euler 奇异区；
- 旧 Client 的 orientation HOLD 未启用；
- SDK RPY 的变化并不足以解释 30°～48° 的 J4 改变。

这说明优先怀疑：

```text
小幅 EE pose 更新
  -> Piper EndPoseCtrl 内部重新求 IK
  -> 在奇异区选择另一关节分支
  -> J4 大幅改变，但 EE 朝向仍近似正确
```

下一次实机测试应把“EE 物理朝向误差”和“J4 关节连续性”作为两个独立指标，不应只通过调大 rotation loss 同时解决。J4 只做离线诊断，不再参与 Client 阻断或动作修改。

## 7. 建议保留的最小核心

最小 Client 不应等于“完全不检查”。建议无条件保留以下正确性与可操作性逻辑：

1. Server metadata contract 校验。
2. 输入/输出 shape 与 NaN/Inf 校验。
3. 相机顺序固定为 `[up,wrist]`。
4. 实测关节到 J6 pose 的 FK，与训练 convention 一致。
5. Rot6D 正交投影到合法 SO(3)。
6. SO(3) 到 SDK RPY 的确定性、连续等价表示转换。
7. SDK 单位转换与整数 count 生成。
8. START、STOP、HOLD、QUIT 和异常断连。
9. 每次 inference 与 command 的结构化日志。

这些属于系统 contract，不建议做成大量可关闭开关。

## 8. 已从主路径移除的逻辑

第一轮简化已删除：

```text
enable_measured_j4_guard
measured_j4_limits_deg
max_measured_j4_step_deg
previous_measured_j4
check_measured_j4()
```

`robot.max_relative_target` 也已从 EE-pose YAML 删除；工控机当前 Piper LeRobot 实现的默认值本就是 `None`。
J4 仍保留在 observation 和 JSONL 中作为诊断指标，但不参与阻断或修改动作。

以下“数值设置成近似关闭”或已关闭的逻辑也已删除：

```text
max_rotation_delta_deg: 180
max_continuous_rpy_step_deg: 360
enable_near_singularity_orientation_hold: false
singularity_pitch_threshold_deg
enable_continuous_rpy
```

连续 RPY 选择仍保留，但它现在是无开关的固定表示转换，不再承担 orientation HOLD 或 RPY step 阻断。

不要长期保留“开关开启、阈值却等价于关闭”的组合。应在实验 profile 中明确选择：

```text
raw_ee：不修改合法模型目标，只做表示转换；
bounded_ee：启用 workspace/translation policy；
diagnostic：不阻断，只记录超界事件。
```

## 9. 已实施的模块边界

第二轮简化已将最容易混淆的四类逻辑抽出：

```text
piper_client_ee_pose.py          键盘、观测、传输、SDK 下发与主循环
piper_ee_pose_adapter.py         Rot6D/SO3/RPY/SDK counts 纯函数
piper_ee_pose_command_policy.py  Identity/Workspace/Diagnostic 笛卡尔策略
piper_ee_pose_runtime.py         显式状态和事件转换
piper_task_completion.py         wrist 连续帧采集、OpenCV 检测接口与禁用实现
```

核心接口可收敛为：

```python
observation = observation_source.read()
trajectory = policy.infer(observation)
for target in trajectory:
    target = command_policy.apply(target, observation)
    command = pose_adapter.to_sdk(target, reference=last_command)
    robot.send(command)
    recorder.record(...)
```

`command_policy` 只允许三种实现：

```text
IdentityCommandPolicy
WorkspaceCommandPolicy
DiagnosticCommandPolicy
```

不再为每项实验逻辑增加一个布尔字段。配置、操作员输入、观测和 recorder 可在后续继续抽出，
但不作为本轮 Phase 2～4 的额外范围。

## 10. 推荐的简化顺序

### Phase 0：冻结当前实机基线

保留 2026-08-25 的 Client、YAML、Server metadata、7 组 JSONL 和图像。记录当前文件 SHA256，避免后续无法复现实机结果。

### Phase 1：删除已关闭的关节保护（已完成）

删除 J4 guard 代码和三个配置字段。J4 继续记录，但不参与控制。确认简化前后的 SDK command 在同一输入下完全一致。

### Phase 2：抽出 pose adapter（已完成）

把 Rot6D、SO(3)、连续 RPY 和 SDK count 生成变成纯函数模块。它只解决表示与单位问题，不读取键盘、不访问网络、不决定 HOLD。

### Phase 3：抽出 command policy（已完成）

把 workspace 与 translation delta 从状态机移出。当前 YAML 自动构建 `WorkspaceCommandPolicy`，保持现有 workspace 和 10 cm XYZ delta 行为。
`IdentityCommandPolicy` 和 `DiagnosticCommandPolicy` 已提供，但尚未增加新 YAML profile 开关。

### Phase 4：收敛状态机（已完成）

使用 `RuntimeState`、`RuntimeEvent` 和 `ClientStateMachine` 管理所有运动状态转换。键盘线程仍只使用小型 `_Flags`
传递操作员事件，但 `_Flags` 不再保存 runtime state。当前状态为：

```text
HOLDING
IDLE
INFERENCING
EXECUTING
SETTLING
HOMING
SHUTDOWN
```

非法转换会抛出 `InvalidStateTransition`。STOP、ERROR 和 TASK_COMPLETED 可从任意运行状态进入 HOLDING。

### 任务完成检测接口（已实现并启用）

`piper_task_completion.py` 定义了：

```text
TaskCompletionContext
TaskCompletionResult
TaskCompletionDetector
OpenCVIlluminatedButtonCompletionDetector
DisabledTaskCompletionDetector
capture_consecutive_camera_frames
detect_illuminated_button_rgb
```

检测算法来自并适配自：

```text
/home/chenzijian/elevator-opencv-handoff
```

为保证工控机部署包自包含，运行时不从该外部目录动态 import，而是把单帧规则和实时连续帧接口放入
EE-pose bundle 的 `piper_task_completion.py`。原仓库处理 BGR 视频帧，LeRobot OpenCV 相机默认输出 RGB，
因此 Client 使用等价的 `RGB -> HSV` 转换，避免颜色通道顺序错误。

检测发生在 `IDLE` 状态、每次准备向模型请求 action 之前。完整顺序为：

```text
采集正常 observation
  -> 直接调用 wrist camera.async_read() 连续读取 N 张新帧
  -> 对 N 张检测帧分别做单帧 OpenCV 判断
  -> 连续 N 帧全部为阳性：TASK_COMPLETED
  -> 否则：正常提交之前采集的 observation 做 inference
```

这里的 N 张帧是 wrist 相机当前连续产生的新帧，不是相邻 N 次 VLA inference 使用的 wrist 图像。
检测帧只进入完成检测器，不进入 VLA payload。当前 YAML 为：

```yaml
enable_task_completion_detection: true
task_completion_consecutive_frames: 3
```

单帧检测规则：

1. 将 wrist RGB 图像转换到 HSV。
2. 通过 `H=5～30`、`S>=100`、`V>=120` 生成橙色二值 mask。
3. 使用 `cv2.connectedComponentsWithStats(mask, connectivity=8)` 对 mask 做 8 邻域连通域标记；这里不是先提取 contour。
4. 排除接触图像边缘 8 px 范围的连通域。
5. 在剩余连通域中选择面积最大的区域；面积至少为 1000 像素时，该帧返回 `is_active=true`。
6. 返回该区域的外接矩形 `bbox`、橙色像素数和归一化 confidence，供日志诊断。

时序确认规则：

- 每轮读取恰好 N 张连续新帧，并计算最长连续阳性长度；只有该长度达到 N 才返回 `completed=true`。
- 当前 `N=3`，所以 `[true,true,true]` 才通过；`[true,true,false]`、单帧闪烁和两帧闪烁都会被拒绝。
- N 必须为正整数，非法配置在 Client 初始化时直接失败。
- 检测关闭时使用 `DisabledTaskCompletionDetector`，始终返回：

```text
completed = false
```

完成判断只在 `IDLE` 执行，不会在 action chunk 的 `EXECUTING` 中途打断机械臂；按钮在执行期间点亮时，
会在本 chunk 完成并经过 `SETTLING`、再次进入 `IDLE` 后进行连续帧确认。

一旦 detector 返回 `completed=true`：

1. Client 不会把这次 observation 发送给模型；
2. 清空未来 action 队列并保持当前位置；
3. 状态转为 `HOLDING`；
4. 锁存 `task_completed=true`；
5. 后续误按 S 会被拒绝，不会重新推理。

状态机已预留 `RESET_TASK` 事件，但当前没有绑定键盘按键或自动重置。在新任务生命周期定义好之前，
重置任务只能通过未来显式接入 `RESET_TASK` 或重启 Client 完成，避免按键完成后误恢复运动。

当前算法的语义边界是“wrist 画面中存在连续点亮的足够大橙色区域”。它不识别按钮上的楼层数字，
因此不能单独证明点亮的是 prompt 指定楼层，也不能证明末端接触成功、机械臂已经撤离或完整任务语义成功。

## 11. 无实机验证方法

现有 `inference_debug.jsonl` 已包含：

- inference 输入与模型原始 action；
- 实测关节与 EE state；
- policy target；
- 最终 command target；
- SDK XYZ/RPY counts；
- workspace、delta、continuous RPY 等诊断字段。

简化前后应运行同一组 replay，至少比较：

```text
policy action shape
planned target
SDK end_pose_counts
RPY reconstruction error
每个 inference 的 action 数量
STOP 后是否立即清空队列
```

若选择与当前相同的策略 profile，除命令时间戳外，SDK counts 应逐项一致。若不一致，必须由一个明确的设计变更解释，不能接受无来源漂移。

## 12. J4 问题的后续路线

按改动成本从低到高：

1. 改变 HOME/初始 EE pitch，使轨迹远离 90° 奇异区，做小规模 A/B。
2. 统计每个 chunk 第 0 步的 J4 跳变、SO(3) 变化和 command RPY。
3. 若 Piper SDK 能提供连续 IK/当前关节 seed，优先启用该接口。
4. 若 SDK 不支持，评估本地 IK + `JointCtrl`，以当前关节为 seed 并加入最小关节位移/冗余项。
5. 只有确认 J4 变化来自模型 EE 朝向误差时，再调整 rotation loss 或清洗姿态标签。

本项目当前不建议把 J4 clamp 重新塞回 Client 主循环来掩盖 IK 分支问题。它可以阻止现象，但不能让 EE 目标与关节解的关系变得连续。

## 13. 验收标准

Client 简化完成需同时满足：

1. 工控机 Client 启动后自动 HOME 到 `idle_action`，完成后在该位置 HOLD。
2. HOME 完成后，操作员只需按一次 S 启动推理。
3. metadata 不匹配时不能连接实机控制。
4. 非有限值、错误 shape、非法 Rot6D 必须失败。
5. STOP/QUIT 能清空未来动作并保持当前位置。
6. 默认 profile 不包含任何 Client 级关节 clamp 或 J4 guard。
7. J4 仍被记录，可做离线诊断。
8. 简化前后的同 profile replay 产生相同 SDK counts。
9. 代码中不再存在用极大阈值模拟“关闭”的保护项。
10. Runtime 使用显式 `HOLDING/IDLE/INFERENCING/EXECUTING/SETTLING/HOMING/SHUTDOWN` 状态。
11. 开启任务完成检测时，连续 N 张新 wrist 帧均为阳性才确认完成；这些检测帧不进入 VLA payload。
12. 任务完成时在下一次 inference 之前进入 HOLDING，且模型不会收到该次 observation。
13. `task_completed` 锁存期间 START 被拒绝，直到显式 RESET_TASK 或重启 Client。
14. 工控机 Client、服务器副本和文档标明同一版本与 SHA256。

## 14. 非目标

本次简化不负责：

- 修改 Piper 固件内部限制；
- 在 Client 中重新训练或修正模型；
- 用 J4 clamp 替代连续 IK；
- 识别点亮按钮的楼层数字，或验证它与 task prompt 指定楼层一致；
- 同时迁移 V-JEPA 2.1；
- 改变现有 action 命令下发节奏。
- 同时改变数据标签和模型结构。

Client 简化、IK/J4 诊断和 V-JEPA 2.1 升级应作为独立实验推进，避免结果无法归因。

## 15. 2026-08-25 第一轮实施记录

已按“Server 源副本 -> 离线验证 -> 工控机”的顺序完成同步。本轮没有启动实机 Client。

| 文件 | Server/工控机一致的 SHA256 |
| --- | --- |
| `piper_client_ee_pose.py` | `4208c2cc8e1f66e4f517ff6535fbe8082924c7527a5bf18a6d59e2754716fe53` |
| `piper_client_config_ee_pose.yaml` | `a1164f4d542a822e9cde10fa3a1172ee52fa8c35d7937b4d2491abd7727d79e3` |
| `piper_client_ee_pose.sh` | `abdfd0c1a79d524bf7556c8c41bd992669d30deca9294a7a08f7f2c1577e2bbb` |

已完成的无实机验证：

- Python `py_compile` 与 shell `bash -n` 通过；
- 工控机 Conda 环境能导入 Client 并解析新 YAML；
- 现有 EE-pose 回归测试 12/12 通过；
- 1,000 组随机 EE pose 下，删除无效保护前后的最终 SDK counts 完全一致；
- mock 状态机验证了“启动自动 HOME -> idle_action HOLD -> 按一次 S -> policy START”。

## 16. 2026-08-25 第二轮模块化实施记录

已完成 Phase 2～4，并按“Server 源副本 -> 离线验证 -> 工控机”的顺序同步。本轮没有启动实机 Client。

| 文件 | Server/工控机一致的 SHA256 |
| --- | --- |
| `piper_client_ee_pose.py` | `36ddfd18aebb39d37e1e7c3086919b9019f0b694ade84f7916c5f7bdd02e4a1c` |
| `piper_ee_pose_adapter.py` | `abd67485286f970d548526cc7933bf7f506a4967524283d68b7b2c85f436197d` |
| `piper_ee_pose_command_policy.py` | `7218e6181871ef5199ddbdcfc14df3a877cc80608ebcab3997726e1d24eedc8e` |
| `piper_ee_pose_runtime.py` | `abbad013715946a5d546c4aa0dccf1dbd9503d32402976200a78188c0cf47f7f` |
| `piper_task_completion.py` | `8ef747d3187493a329428752faf80cb67c3c3361577f1ac31794447c5451e5e8` |
| `piper_client_config_ee_pose.yaml` | `a1164f4d542a822e9cde10fa3a1172ee52fa8c35d7937b4d2491abd7727d79e3` |
| `piper_client_ee_pose.sh` | `678d2fee6a03cd5a0c7e990f61aa99b6c055c8be705eb8b5c13474114387edfc` |

验证结果：

- 新增模块单元测试 10/10 通过；
- 现有 EE-pose 回归测试 12/12 通过，合计 22/22 通过；
- 模块化前后 1,000 组随机 EE pose 的最终 SDK counts 完全一致；
- 工控机 mock 启动流程通过：自动 HOME -> HOLD -> 一次 S -> policy START；
- 工控机 mock 任务完成流程通过：detector 返回完成后 `infer_calls=0`，进入锁存 HOLDING；
- 工控机正式路径的 shell 语法检查和 Python `--help` 模块导入检查通过。

## 17. 2026-08-26 EE-pose 子目录整理记录

EE-pose 部署文件已从 `scripts/` 根目录移入统一子目录：

```text
/home/chenzijian/workspace/vla_jepa_wts/scripts/ee_pose/
  run_server_piper_ee_pose.sh
  piper_client_ee_pose.sh
  piper_client_config_ee_pose.yaml
  piper_client_ee_pose.py
  piper_ee_pose_adapter.py
  piper_ee_pose_command_policy.py
  piper_ee_pose_runtime.py
  piper_task_completion.py
  piper_ee_pose_utils.py
  reliable_policy_client_ee_pose.py
```

工控机 Client bundle 已移入：

```text
/home/mc509/Workspace/VLA/v2_pi0.5/ee_pose/
```

工控机 `v2_pi0.5/` 根目录中的 9 份 EE-pose 旧副本已在新目录通过哈希和导入检查后删除。
历史 joint-space Client/Server 文件未修改。

Server 启动命令更新为：

```bash
cd /home/chenzijian/workspace/vla_jepa_wts
bash scripts/ee_pose/run_server_piper_ee_pose.sh
```

工控机 Client 启动命令更新为：

```bash
cd /home/mc509/Workspace/VLA/v2_pi0.5/ee_pose
bash piper_client_ee_pose.sh
```

额外哈希：

| 文件 | SHA256 |
| --- | --- |
| `piper_ee_pose_utils.py` | `9e038a756be30ffc76e2ca7f9f1d1590f92aefbf6b17e1aba5b8f068a895af19` |
| `reliable_policy_client_ee_pose.py` | `e072d199d09994549bb2823e9f74c2f844a8fb7322d7a120bfa23731c9d5ef7b` |
| `run_server_piper_ee_pose.sh` | `3feceecbcf0866b8c5391d478f53dd31acf05c78a9d79c42c9556dc1d8b3275f` |

移动后验证：

- Python `py_compile` 通过；
- Client 和 Server 两个 shell 脚本 `bash -n` 通过；
- EE-pose 单元/回归测试 22/22 通过；
- Server launcher 移动后的 project root 正确解析为 `/home/chenzijian/workspace/vla_jepa_wts`；
- 工控机新目录的 9 个 Client 文件与 Server 源副本 SHA256 一致；
- 工控机新路径的 Python `--help` 导入检查和 shell 语法检查通过。

本轮未启动 Server 或实机 Client。

## 18. 2026-08-26 wrist OpenCV 任务完成检测集成记录

任务完成接口已从禁用占位实现升级为可配置的实时 wrist 连续帧检测，并按
“Server 源副本 -> 离线验证 -> 工控机”的顺序完成同步。

当前配置：

```yaml
enable_task_completion_detection: true
task_completion_consecutive_frames: 3
```

本轮变更后的 Server/工控机一致哈希：

| 文件 | SHA256 |
| --- | --- |
| `piper_client_ee_pose.py` | `297393608f40434f762d57237ab6b14a3bad4d73811b7709bb620c745083d6fb` |
| `piper_task_completion.py` | `ca224cfc29e37cb64b0c05868c4ccc9b01501423678904060113a52bbd2f3e82` |
| `piper_client_config_ee_pose.yaml` | `a4a09f2438a50a7a9c755f58fee90e8788b940a7611a47a9ea3d3bc702b6f2f0` |

验证结果：

- 新增完成检测与连续相机采样测试 3 项，EE-pose Client 模块测试共 13/13 通过；
- 现有 EE-pose inference 回归测试 12/12 通过；
- `elevator-opencv-handoff` 自身测试 6/6 通过；
- 工控机 `piper_lerobot_v044` 环境确认 OpenCV 4.13.0 可用；
- 工控机脚本 `py_compile`、正式 launcher `PYTHONPATH` 下的 `--help` 导入检查通过；
- 工控机合成 RGB wrist 帧 smoke test 通过：3 个连续阳性确认完成，2 个阳性加 1 个阴性不会完成；
- 未启动 Server 或实机 Client，未连接或移动机械臂。
