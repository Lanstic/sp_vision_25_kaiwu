# 哨兵上位机自瞄：模块职责、参数与协同说明

[返回分支首页](../readme.md) · [仿真目录](../sim/README.md) · [RM 2027 离线回放](../sim/armor27/README.md)

本文对应 `fix/sentry-tracking-prediction` 的 C++ 工程，重点说明 [auto_aim_debug_mpc.cpp](../src/debug/auto_aim_debug_mpc.cpp) 和 [standard3.yaml](../configs/standard3.yaml)。其他入口和配置可能不同。

文档最初基于 `83774b8`，后续更新至 `dd7b13f`。核对当前参数时以所选入口实际加载的配置为准。下位机协议和执行安全需要单独核对。

## 1. 一句话理解整个系统

**检测模块负责“看到装甲板”，Solver 负责“算出三维位置”，Tracker/Target 负责“选谁并估计运动”，Planner 负责“打未来哪块板”，Searcher 负责“没目标去哪找”，Gimbal 负责“把角度和请求可靠送到下位机”。**

```text
海康相机150 FPS
  -> Camera 帧 + 接收时间戳
  -> YOLOv5 + 传统角点修正
  -> Armor 检测结果
  -> Solver PnP + 相机/云台/世界坐标变换
  -> Tracker 优先级、候选确认、EKF
  -> optional<Target> 最新值队列
  -> Planner 预测、弹道、MPC
  -> Searcher 丢目标后的整圈W型搜索
  -> 真实云台误差门控 + 开火稳定计时
  -> Gimbal 0x5A串口帧
  -> 下位机云台/发射机构
```

## 2. 当前主入口与线程

### 2.1 主入口

| 文件 | 职责 |
|---|---|
| `src/debug/auto_aim_debug_mpc.cpp` | 当前调试/主自瞄入口；创建相机、云台、检测、解算、跟踪、规划、搜索模块；组织线程、门控、曲线输出 |
| `src/standard/standard_mpc.cpp` | 正式模式入口；额外包含能量机关/录制逻辑，自瞄部分复用 `Planner` |

### 2.2 线程和队列

1. **相机采集线程**：`io/hikrobot/hikrobot.cpp` 以150 FPS接收图像，写入容量为1的图像队列。
2. **视觉主循环**：依次执行 `Camera::read` → `Gimbal::q(t)` → `Solver::set_R_gimbal2world` → `YOLO::detect` → `Tracker::track` → 将最新目标推入 `target_queue`。
3. **100 Hz规划线程**：取最新目标，调用 `Planner::plan`；无目标时调用 `Searcher::search`；做开火收敛门控；调用 `Gimbal::send` 并写 PlotJuggler。
4. **云台读线程**：`Gimbal::read_thread` 解析0x5A遥测，更新姿态、角度、速度并写入SLERP插值队列。

启动保护：规划线程在收到第一帧有效云台姿态前只发送释放控制，不发送yaw/pitch角度；否则默认全0状态会被搜索模块误当成真实姿态，造成开机自动低头。

图像队列和目标队列都保留“最新值优先”语义。相机满队列时当前实现丢弃新帧，若推理长期慢于采集，可能留下旧画面；不要在没有测试的情况下随意改队列策略。

### 2.3 时间戳

- 相机时间戳取收到帧时的 Jetson `steady_clock`，不是硬件曝光结束时间戳。
- 下位机IMU时间戳与Jetson不同源，因此上位机在收到IMU帧时打本机时间戳。
- 主循环用相机时间戳调用 `Gimbal::q(t)`，对前后两帧IMU姿态做SLERP。
- 时间戳若错位，会表现为“预测角正确但云台画面滞后/超前”。

## 3. 文件与模块职责

### 3.1 输入输出

| 文件/目录 | 职责 | 修改影响 |
|---|---|---|
| `io/camera.*` | 根据 `camera_name` 选择相机驱动 | 改错会启动失败或打开错误设备 |
| `io/hikrobot/*` | 海康相机曝光、增益、150 FPS采集、断线守护 | 曝光/增益直接影响检测延迟、噪声和灯条过曝 |
| `io/gimbal/gimbal.*` | 串口通信、0x5A/旧协议识别、IMU插值、0x5A控制帧 | 改协议字段会影响云台安全与发射 |
| `io/gimbal/protocol.*` | 旧ASCII协议序列化，仅兼容/测试使用 | 不参与当前0x5A主路径 |
| `tools/thread_safe_queue.hpp` | 线程安全队列、超时读取、满时覆盖/丢弃策略 | 直接影响延迟与丢帧行为 |
| `tools/plotter.*` | UDP发送PlotJuggler JSON | 只影响调试显示，不应阻塞控制 |
| `tools/exiter.*` | 捕获Ctrl+C并请求退出 | 不是硬件急停，仍需物理/遥控急停 |

### 3.2 检测与几何

| 文件/目录 | 职责 |
|---|---|
| `tasks/auto_aim/yolo.*` | 检测后端统一入口，按 `yolo_name` 选择v5/v8/v11 |
| `tasks/auto_aim/yolos/yolov5.*` | 当前启用的YOLOv5 OpenVINO推理、关键点输出、NMS、阈值过滤、传统角点修正入口 |
| `tasks/auto_aim/detector.*` | 传统二值化/灯条几何/装甲板拼板，也可修正YOLOv5框内角点 |
| `tasks/auto_aim/classifier.*` | 数字/装甲板类型分类和置信度 |
| `tasks/auto_aim/armor.*` | Armor/Lightbar数据结构与几何误差 |
| `tasks/auto_aim/solver.*` | PnP、相机→云台→世界坐标变换、yaw优化、重投影调试 |

`R_camera2gimbal`、`t_camera2gimbal`、相机内参和畸变系数直接进入三维位置解算，不是“只用于画图”的参数。修改这些参数必须重新标定。

### 3.3 目标选择与状态估计

| 文件 | 职责 |
|---|---|
| `tasks/auto_aim/tracker.*` | 敌方颜色过滤、优先级排序、中心/边缘排序、候选确认、状态机、发散/NIS检查、建航迹 |
| `tasks/auto_aim/target.*` | 11维旋转目标EKF、预测、观测更新、装甲板枚举、静止速度阻尼 |

Target EKF状态顺序：

```text
[0] x     旋转中心世界系X
[1] vx    X方向速度
[2] y     旋转中心世界系Y
[3] vy    Y方向速度
[4] z     旋转中心世界系Z
[5] vz    Z方向速度
[6] a     基准装甲板角度
[7] w     目标旋转角速度(rad/s)
[8] r     短半径
[9] l     长短半径差
[10] h    高低装甲板高度差
```

当前优先级 `mode: 1`：三/四号最高，一号次之，五号/哨兵再次，二号较低，前哨站/基地最低。目标排序先排除画面边缘，再按优先级，最后按归一化画面中心距离。

### 3.4 规划、预测与搜索

| 文件 | 职责 |
|---|---|
| `tasks/auto_aim/planner/planner.*` | 装甲板锁定、飞行时间迭代、弹道解算、参考轨迹、yaw/pitch MPC、开火候选、残余下偏补偿 |
| `tasks/auto_aim/planner/tinympc/*` | TinyMPC/ADMM数值求解器 |
| `tasks/auto_aim/searcher.*` | 丢目标后保持、抬头、整圈W型搜索 |
| `tools/trajectory.*` | 弹丸无空气阻力弹道，输出pitch和飞行时间 |
| `tools/extended_kalman_filter.*` | 通用EKF和NIS统计 |
| `tools/math_tools.*` | 角度归一化、四元数/欧拉角、球坐标数学工具 |

Planner当前预测与MPC参数：

- `DT=0.01 s`，`HORIZON=100`，`HALF_HORIZON=50`。
- 参考轨迹覆盖未来约1 s，发送半时域约0.5 s处的状态。
- yaw/pitch各自用一维模型 `[角度, 角速度]` 和角加速度控制。
- `plan.target_yaw/pitch` 是弹道预测的理想命中角；`plan.yaw/pitch` 是MPC后实际下发的角度。
- 0x5A路径目前只发送角度，`yaw_vel/yaw_acc/pitch_vel/pitch_acc` 主要用于曲线/控制前馈保留，不会下发到下位机。
- 最终MPC位置修正相对目标角限制在约0.2°，是逆时针过冲保护，不是通用高动态限制。

Searcher当前行为：

- 丢失目标后先保持当前实测姿态2.0 s（`search_delay_s`），给旋转车辆的装甲板转到下一面留出时间，避免短暂不可见就立刻整圈搜索。
- 等待期间云台不转圈、不点头；目标在2.0 s内重新出现则立即取消等待并恢复跟踪。
- 2.0 s后仍无目标才开始搜索：以当前实测pitch为中心，做幅值约25°（峰峰值约50°）、周期2 s的标准正弦上下摆动；半个周期后必然跨越到当前姿态的另一侧，避免整段偏向同一方向。
- yaw用4 s与底盘小陀螺正方向相反地匀速完成一整圈；4 s内pitch恰好完成两个完整正弦周期，圈间位置和速度均连续，不减速停顿。
- 搜索从启动时实测姿态开始，不沿用旧规划角。
- 搜索全程 `fire=false, fric_on=false`，出现有效目标立即退出。

### 3.5 开火与通信

`Planner::plan()` 先产生MPC内部开火候选；主入口再做物理收敛门控：

1. `auto_fire=true` 且当前帧有目标。
2. MPC内部参考误差小于 `fire_thresh`。
3. 真实云台yaw/pitch与理想命中角误差均不超过 `auto_fire_gimbal_tolerance`。
4. 以上条件连续保持 `auto_fire_hold_time`。
5. 目标丢失、换目标/装甲板类型、误差超限时立即清零等待计时。

但**上位机发送 `fire/fric_on` 不等于下位机会真实拨弹**。下位机还必须：

- 解析0x5A帧中的 `shoot.fire`、`shoot.fric_on`；
- 允许视觉开火状态进入发射状态机；
- 检查摩擦轮反馈就绪、拨弹轮在线、热量限制、遥控停止开关与急停；
- 在USB断流时及时撤销开火请求。

当前固件不动时，自主开火只能完成上位机侧准备，不能宣称已经能打。

## 4. 参数说明与改动影响

逐项中文注释已经写入 `configs/standard3.yaml`。下面按调参时最常改动的组别说明。

### 4.1 检测与相机

| 参数 | 作用 | 调大/开启的影响 | 调小/关闭的影响 |
|---|---|---|---|
| `enemy_color` | 敌方颜色过滤 | 改错会无目标 | 无“调小”概念 |
| `yolo_name` | 检测模型 | 换模型需重新测速度/召回 | 不能留空 |
| `device` | OpenVINO设备 | GPU可能更快 | CPU通常更稳 |
| `min_confidence` | 分类/传统置信度 | 更少误检、更多漏检 | 召回高、误检多 |
| `use_traditional` | YOLO框内传统角点修正 | 角点可能更准 | 速度略快、对神经网络角点依赖更大 |
| `threshold` | 传统二值化门限 | 暗灯条可能更少 | 背景误检会增加 |
| `use_roi` / `roi` | 只检测局部区域 | 速度快、视野受限 | 当前关闭时参数不生效 |
| `exposure_ms` | 相机曝光，当前5 ms用于提亮，仍低于150 FPS的6.67 ms帧周期 | 更亮但运动模糊/延迟增加 | 更清晰但暗目标漏检；掉帧时回退2.5 ms |
| `gain` | 相机增益 | 更亮但噪声/过曝增加 | 噪声低但暗目标少 |
| `camera_matrix/distort_coeffs` | 相机内参/畸变 | 改错会系统性距离误差 | 不能凭感觉改 |
| `R_camera2gimbal/t_camera2gimbal` | 相机相对云台外参 | 改错会整体偏移和预测误差 | 必须重新手眼标定 |

注意：当前 `roi.height=600` 大于720×540中的图像高度540；只有 `use_roi=false` 时安全。启用ROI前必须先把ROI改成合法像素范围。

### 4.2 跟踪与优先级

| 参数 | 作用 | 调大影响 | 调小影响 |
|---|---|---|---|
| `mode` | 目标优先级策略 | 1为当前哨兵策略 | 改动会改变目标选择 |
| `min_detect_count` | 连续帧建航迹 | 更稳但首锁慢 | 更快但误检风险高 |
| `max_temp_lost_count` | 普通目标短时丢失容忍 | 更容易续跟旧目标 | 更快掉目标/进入搜索 |
| `outpost_max_temp_lost_count` | 前哨站短时丢失容忍 | 更耐遮挡 | 前哨站容易重锁 |

当前 `min_detect_count=1` 使弱目标首帧即可建航迹，这是主动发现能力强的主要原因，也意味着必须保留候选确认和发散检测来兜底。

### 4.3 偏置、延迟与预测

| 参数 | 单位 | 说明与影响 |
|---|---:|---|
| `yaw_offset` | degree | 全局左右零偏；增大使目标整体向一个方向移动，不修动态形状 |
| `pitch_offset` | degree | 固定俯仰偏置；过大近远距会产生相反误差 |
| `camera_muzzle_vertical_offset_m` | m | 相机在发射器上方约0.085 m；按`atan(0.085/d)`抬枪，使目标落在画面中心偏下；1 m影响最大、远距递减 |
| `comming_angle/leaving_angle` | degree | 仅旧 `Aimer` 使用；当前Planner不读取 |
| `decision_speed` | rad/s | 只决定高低速延迟档；不是最大转速。当前7，所以4 rad/s会走低速档 |
| `high_speed_delay_time` | s | 高速档额外提前预测；增大会更超前、易过冲 |
| `low_speed_delay_time` | s | 低速档额外提前预测；当前0 |
| `search_delay_s` | s | 目标丢失后保持当前指向的等待时间，当前2.0；增大可避免旋转目标换板时误入整圈搜索，过大会减慢主动寻找 |
| `prediction_linear_deadband/full_speed` | m/s | 小速度平滑压零；deadband/carrier过高会伤害慢速目标 |
| `prediction_angular_deadband/full_speed` | rad/s | 小角速度平滑压零；4 rad/s远高于0.30，不会被压低 |

调静止漂移优先检查 `prediction_*` 与 `fire_thresh`，不要用增大固定 `pitch_offset` 去掩盖动态预测问题。

### 4.4 开火门控与旧Shooter参数

| 参数 | 当前是否生效 | 说明 |
|---|---|---|
| `first_tolerance/second_tolerance/judge_distance` | 仅旧Shooter | 当前 `auto_aim_debug_mpc` 走Planner，不读取这三项 |
| `auto_fire` | 生效 | Planner总开火开关，也控制预转摩擦轮请求 |
| `fire_thresh` | 生效 | MPC内部参考误差阈值，rad；越小越保守 |
| `auto_fire_gimbal_tolerance` | 生效 | 真实云台与目标角误差，degree；越小越难发 |
| `auto_fire_hold_time` | 生效 | 收敛需连续保持时间，s；越大越安全但延迟高 |

### 4.5 MPC参数

| 参数 | 含义 | 调大影响 | 调小影响 |
|---|---|---|---|
| `max_yaw_acc/max_pitch_acc` | 角加速度硬边界 | 响应快、更容易抖/过冲 | 平滑、跟踪滞后 |
| `max_yaw_vel/max_pitch_vel` | 角速度状态边界 | 放宽限制；999基本等于放开 | 限制快速旋转能力 |
| `Q_yaw/Q_pitch` | 状态误差权重 | 更追参考、输出更硬 | 更柔和、误差更大 |
| `R_yaw/R_pitch` | 控制量权重 | 更保守平缓 | 更激进、易振荡 |

MPC不应对单次现象直接大幅改Q/R。先确认检测、EKF `w`、端到端延迟和目标板切换都合理，再小幅调整。

### 4.6 通信与其他硬件

| 参数 | 说明 |
|---|---|
| `com_port` | 0x5A虚拟串口，必须与 `/dev/gimbal` 对应 |
| `bullet_speed_default` | 0x5A遥测无有效弹速时的兜底值，当前22 m/s；直接影响飞行时间和提前量 |
| `quaternion_canid/bullet_speed_canid/send_canid/can_interface` | 旧CBoard/CAN路径字段；当前0x5A Gimbal不读取 |
| `yaw_kp/yaw_kd/pitch_kp/pitch_kd` | 旧实现保留；当前闭环在下位机，0x5A上位机路径不读取 |
| `model/fire_gap_time/predict_time` | 能量机关链路参数，自瞄debug入口不读取 |

## 5. 自主开火当前边界

当前上位机已具备：

- 读取 `auto_fire`；
- 生成开火候选；
- 真实云台角度收敛门控；
- 连续稳定计时、换目标重置；
- 0x5A帧写入 `fire/fric_on`；
- PlotJuggler 输出 `fire_candidate/fric_on/fire_yaw_error/fire_pitch_error`。

当前仍缺：

- 当前现场固件是否解析并使用 `fire/fric_on` 必须再次核实；
- 0x5A遥测的 `bullet_count` 当前固定为0，`/fired` 不能代表真实发弹数；
- 0x5A不携带下发的速度/加速度，属于纯角度下发；
- 固件侧仍需保留摩擦轮反馈、热量、离线、急停、USB超时停火。

后续若允许改固件，应在上位机加独立开火看门狗与单发/连发模式，在固件端通过最小状态机消费 `fire/fric_on`，不能在无验证情况下删除现有保护。

## 6. 4 rad/s动态目标改造路线

### 6.1 当前已经具备

- EKF可估计任意角速度 `w`，普通目标未写死低转速上限；
- `prediction_angular_full_speed=0.30`，4 rad/s不会被速度阻尼压低；
- `armor_id`会锁定当前板，并在约55°或收益超过6°时换板；
- Planner会按飞行时间预测命中时刻，并做3次飞行时间迭代；
- 已有边缘预切换和候选确认，降低换板/换目标抖动。

### 6.2 当前硬限制和风险

| 风险 | 位置/原因 | 影响 |
|---|---|---|
| 下位机USB云台限速 | 附件新版固件参考包中 `USB_GIMBAL_MAX_RATE=3.0 rad/s` | 目标4 rad/s时云台设定值物理上追不满，必然滞后 |
| 延迟预测未覆盖4 rad/s验证 | 当前 `high/low_speed_delay_time=0` | 4 rad/s时系统总延迟可能造成明显相位滞后 |
| `decision_speed=7` | 4 rad/s仍走低速档 | 当前两档都是0，暂无差别，但未来加延迟会走错档 |
| 装甲板可见窗口短 | 4 rad/s转一块板约90°/4=0.39s，还要扣除曝光/推理/通信/飞行 | 需要提前换板和准确命中时刻 |
| 换板锁定逻辑未实测4 rad/s | `armor_id`约55°换板 | 可能提前/滞后换板 |
| 物理开火门控 | 0.8°、0.12s；高速下误差更难维持 | 可能不发射或发射过晚 |
| MPC修正0.2°补丁 | 逆时针低速场景补丁 | 高速场景可能限制必要修正，需单独测试 |
| 弹速兜底固定22 m/s | 0x5A无实时弹速 | 实际弹速不同会直接造成相位/弹道偏差 |

### 6.3 建议实现顺序

1. **先测不会改机体的数据**：用旋转靶或录包采集4 rad/s下的 `w`、装甲板切换、`target/plan/gimbal`、检测到控制耗时。
2. **上位机本地改造**：
   - 将高速分档策略针对3~4.5 rad/s重新标定；
   - 为不同 `w` 设计延迟/飞行时间补偿；
   - 核实4 rad/s下 `armor_id`换板阈值；
   - 增加高速开火稳定性窗口/最短间隔，避免门控抖动；
   - 必要时给MPC修正限制加按角速度分档，而不是继续放大固定值。
3. **固件获准后再改**：
   - 将USB云台设定值限速从3 rad/s提高到至少5 rad/s，或改成与角速度前馈一致的安全限速；
   - 明确是否传输速度/加速度前馈；
   - 继续保留机械行程、电流和急停保护。
4. **验收顺序**：静止→1 rad/s→2 rad/s→4 rad/s；先不拨弹看跟踪误差，再单发，再连续开火。

## 7. 团队协作与修改规则

1. 修改前先确认参数属于哪个模块；不要修改当前入口不读取的旧参数并期待生效。
2. 一次只改一组相关参数，记录旧值、新值、测试条件、曲线和结论。
3. 修改 `standard3.yaml` 必须保留中文注释；新增参数同步写入本文档和配置示例。
4. 禁止用固定 `pitch_offset` 代替距离相关视差，禁止重复叠加完整85 mm镜头高度差。
5. 涉及开火、串口协议、摩擦轮、热量/离线保护时，提交说明必须写清安全边界和回滚值。
6. 实机测试前清空枪膛或可靠架空，保留遥控急停，先跑纯软件测试和不发射搜索。
7. 没有实际编译或实车验证时，日志中写“未验证”，不能把旧结果当成新提交结果。

## 8. 快速调参决策表

| 现象 | 优先检查 | 不建议 |
|---|---|---|
| 静止目标持续漂 | `prediction_*`、EKF发散、`target_z/vz` | 直接改yaw/pitch大偏置 |
| 逆时针预测过冲 | `fire_thresh`、MPC修正、飞行时间、`w` | 把 `pitch_offset` 大幅加大 |
| 近靶偏低 | `camera_muzzle_vertical_offset_m`、`pitch_offset` | 只改固定角度而忽略距离 |
| 远/近靶误差方向相反 | 视差补偿和相机外参 | 用一个固定偏移覆盖所有距离 |
| 目标丢失后原地停 | `max_temp_lost_count`、搜索状态、`fire=false` | 没有确认就增加底盘动作 |
| 4 rad/s跟不上 | 下位机USB限速、总延迟、换板、飞行时间 | 只提高 `max_yaw_acc` |
| 目标切换来回跳 | 候选确认帧数、优先级、边缘预切换 | 把 `min_detect_count` 无脑改大 |
| 有候选但不发射 | 真实姿态误差、稳定时长、固件是否消费fire位 | 只降低 `fire_thresh` |
