# 哨兵上位机自瞄：模块职责、参数与协同说明

> 适用入口：`./build/auto_aim_debug_mpc configs/standard3.yaml`
>
> 当前文档基线：`fix/multi-target-fallback`（团队分支 `dd7b13f` 之上的本地修复分支）
>
> 本文只说明当前上位机实现；下位机协议和执行安全必须单独核对。

## 1. 一句话理解整个系统

**检测模块负责“看到装甲板”，Solver 负责“算出三维位置”，Tracker/Target 负责“选谁并估计运动”，Planner 负责“打未来哪块板”，Searcher 负责“没目标去哪找”，Gimbal 负责“把角度和请求可靠送到下位机”。**

```text
海康相机150 FPS
  -> Camera 帧 + 接收时间戳
  -> YOLOv5 + 传统角点修正
  -> Armor 检测结果
  -> Solver PnP + 相机/云台/世界坐标变换
  -> Tracker 优先级、候选确认、EKF
  -> 携带采集时间的帧快照（optional<Target> + capture_time）
  -> 帧龄/IMU时效门控（过期则禁止控制并复位等待与搜索）
  -> Planner 预测、弹道、MPC
  -> Searcher 丢目标后的HOLD/整圈+正弦搜索
  -> 真实云台误差门控 + 开火稳定计时
  -> Gimbal 0x5A串口帧
  -> 下位机云台/发射机构
```

## 2. 当前主入口与线程

### 2.1 主入口

| 文件 | 职责 |
|---|---|
| `src/auto_aim_debug_mpc.cpp` | 当前调试/主自瞄入口；创建相机、云台、检测、解算、跟踪、规划、搜索模块；组织线程、门控、曲线输出 |
| `src/standard_mpc.cpp` | 正式模式入口；额外包含能量机关/录制逻辑，自瞄部分复用 `Planner` |

### 2.2 线程和队列

1. **相机采集线程**：`io/hikrobot/hikrobot.cpp` 以150 FPS接收图像，写入容量为1的图像队列；队列满时覆盖旧帧。
2. **视觉主循环**：依次执行 `Camera::read` → `Gimbal::q(t)` → `Solver::set_R_gimbal2world` → `YOLO::detect` → `Tracker::track` → 将本帧快照（采集时间，及可选的唯一目标）覆盖推入 `target_queue`。
3. **100 Hz规划线程**：取最新帧快照，先检查帧与IMU时效，再调用 `Planner::plan`；新鲜但无目标时调用 `Searcher::search`；做开火收敛门控；调用 `Gimbal::send` 并写 PlotJuggler。
4. **云台读线程**：`Gimbal::read_thread` 解析0x5A遥测，更新姿态、角度、速度、遥测本机接收时间并写入SLERP插值队列。

启动或断流保护：规划线程在无已处理帧、帧龄超过 `frame_timeout_s`、无有效IMU或IMU遥测超过 `imu_timeout_s` 时只发送 `control=false/fire=false/fric_on=false`，不发送yaw/pitch角度；并清零火控等待计时、复位Searcher HOLD/SEARCH进度与Planner暂存目标。收到新鲜帧后，有目标则正常规划，确实无目标则从当时重新等待 `search_delay_s`。

相机单槽和规划输入队列都保留“最新值优先”语义：相机处理慢时丢弃旧帧、保留最新到达帧；断流或 `capture_stop()` 时清空，重连前不会把上一段流的残帧交给消费方。fps不会因覆盖策略提高，持续过载仍会丢帧。

### 2.3 时间戳与时效

- 相机时间戳取SDK把缓冲交还后（`MV_CC_GetImageBuffer` 返回成功）的 Jetson `steady_clock`，不是硬件曝光结束时间戳，不含曝光、设备缓存、USB/网络传输。
- 下位机IMU时间戳与Jetson不同源，因此上位机在收到有效IMU帧时记录本机接收时间 `GimbalState::stamp`。`valid`仅表示曾经收到，是否实时还必须看 `stamp` 的年龄。
- `Target` 在相机时间 `t` 构造和预测，`frame_time()` 返回最近一次对应相机时间；Tracker消费的每帧都带 `t`。`tools::input_freshness` 只把存在时间戳、时钟未倒退且年龄不超过阈值的输入判为新鲜。
- 主循环用相机时间戳调用 `Gimbal::q(t)`，对前后两帧IMU姿态做SLERP；拿不到样本时最多等待约2 ms并使用最近有效姿态兜底，不再长时间阻塞。
- 调试入口默认帧龄与IMU年龄阈值均为0.30 s（`configs/sentry.yaml` 与 `configs/standard3.yaml` 显式写出，非正值回退0.30 s）；经过300 ms仍有效，超过则失效。ROS 2桥接按参数 `target_timeout_s`（默认0.3 s）对采集时间判定 `frame_fresh`，云台遥测用既有 `gimbal_timeout_s`（默认0.5 s）判定。
- 时间戳若错位，会表现为“预测角正确但云台画面滞后/超前”；帧龄阈值只是停止使用过期结果，并不找回已经损失的检测时间。

## 3. 文件与模块职责

### 3.1 输入输出

| 文件/目录 | 职责 | 修改影响 |
|---|---|---|
| `io/camera.*` | 根据 `camera_name` 选择相机驱动 | 改错会启动失败或打开错误设备 |
| `io/hikrobot/*` | 海康相机曝光、增益、150 FPS采集、断线恢复 | 曝光/增益直接影响检测延迟、噪声和灯条过曝；恢复策略决定误复位与清理 |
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
| `tasks/auto_aim/tracker.*` | 敌方颜色过滤、优先级排序、中心/边缘排序、候选确认、状态机、发散/NIS检查、建航迹。原目标仍在场时仅高优先级/边缘候选连续2帧切换；原目标当帧缺失但画面仍有其他目标时立即接管排序最佳目标（输出非空、不触发Searcher），只有画面完全无可跟踪目标才进入temp_lost与丢失搜索 |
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

- 丢失目标后先保持当前实测姿态2.0 s（`search_delay_s`，用户确认的上线策略；`configs/sentry.yaml`、`configs/standard3.yaml` 及代码缺省均为2.0，ROS 2节点从同一配置路径构造Searcher）。给旋转车辆的装甲板转到下一面留出时间，避免短暂不可见就立刻整圈搜索。
- 等待期间云台不转圈、不点头；目标在2.0 s内重新出现则立即取消等待并恢复跟踪。
- `Searcher::phase()` 区分 `IDLE`（未进入丢失流程/正在跟踪）、`HOLD`（丢失后等待）与 `SEARCH`（已开始整圈+正弦）；`reset()` 清空丢失/等待/搜索进度但保留配置的等待值。断流、无有效IMU、未使能时复位，恢复新鲜输入后重新从HOLD计时，不沿用断流前的搜索相位。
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
| `search_delay_s` | s | 目标丢失后保持当前指向的等待时间，当前及上线策略均为2.0；增大可避免旋转目标换板时误入整圈搜索，过大会减慢主动寻找 |
| `frame_timeout_s` | s | 仅调试入口：相机帧年龄超过该值即禁止控制并复位；默认/当前0.30，恰好300 ms有效，非正或非有限值回退0.30 |
| `imu_timeout_s` | s | 仅调试入口：最近有效IMU遥测本机接收时间超过该值即禁止控制并复位；默认/当前0.30，非正值回退0.30 |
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

### 4.7 相机恢复、控制时效与诊断

- **单槽相机队列**：`ThreadSafeQueue<CameraData,true>` 容量1，满时覆盖旧帧；采集线程退出、`capture_stop()` 后清空。`GimbalState::stamp`、Target采集时间与帧快照一起构成控制时效，不从旧结果继续外推/开火。
- **海康恢复**：一次 `MV_E_NODATA` 只说明本次100 ms没取到数据；连续1、2次继续等待，连续第3次才结束本次采流。其他取图错误立即结束本次采流。守护线程只有在本次 `StartGrabbing` 成功后才 `reset_usb()`；枚举/CreateHandle/OpenDevice/StartGrabbing失败不复位USB，只清理实际到达的阶段。释放按 StopGrabbing（仅已抓流）→ CloseDevice（仅已打开）→ DestroyHandle（仅已创建）顺序；某步返回错误只告警并继续后续步骤。转换失败/未知像素格式/构造或入队异常都先通过守卫归还SDK缓冲。
- **恢复边界**：这是恢复策略缓解和资源保证，不证明线材、供电、USB负载或调度根因已解决。现场仍需记录首个返回码、连续无数据次数、是否进入过采流并结合日志判断；代码没有在实机验证前宣称消除 `0x80000007`。
- **调试叠加层**：`debug_display=true` 时创建可拖动缩放的 `WINDOW_NORMAL` 窗口，显示图仍是处理图的0.5倍（不提高算法分辨率），刷新受 `display_hz`（默认30 Hz）限制。左上角三行分别显示状态 `NO FRAME/TRACK/HOLD/SEARCH`、`raw/kept`（过滤前/后框数）、`id/next`（当前匹配板号及下一板序号；无目标为-）。关闭显示后不做绘制、imshow或waitKey。
- **分段统计**：调试入口每5 s写日志。`camera stats` 保留 read、gimbal.q、yolo.detect、tracker.track、reproject、display 的平均/最大值及本周期帧数；`camera diagnostics` 给出该周期 `frames/elapsed` 的 `fps`、`age`（SDK交还时间到跟踪完成的帧年龄）和 `ui`（绘制+显示+waitKey合计，仅显示帧）平均/最大值。各段最大值可能来自不同帧，不能相加当作单帧总耗时；显示关闭时ui样本为0。`planner stats` 周期同为5 s。
- **ROS 2状态**：保留原字段，新增 `frame_age_ms`（无已处理帧为-1）、`frame_fresh`、`frame_timeout_ms`、`pre_detect_ms`（采集时间到YOLO开始）、`detect_ms`（YOLO调用）、`candidate`（tracker处于`detecting`候选确认）、`hold`（搜索器处于HOLD）与 `search_phase`（`IDLE/HOLD/SEARCH`）。使能但帧过期、无已处理帧或云台遥测不新鲜时：`engaged=false`、`control=false`、`target_present=false`，不发布新的 `/cmd_gimbal_joint` 位置指令，并复位等待、搜索和规划器暂存目标。
- **ROS 2节流**：只看上一处理周期 tracker 过滤后是否完全没有框；仍有框（含候选确认/短时丢失容错）不额外休眠，完全无框才按 `search_detect_hz` 限频，冷却从上轮处理开始时刻起算。此节点仍无 `/cmd_shoot` 发布者，自主开火不在本节点启用。
- **验证边界**：队列覆盖/清理、300 ms边界、Searcher阶段/复位有离线测试；海康恢复用假SDK/假USB在Linux CTest验证调用与回收路径。Jetson上的编译、6项离线测试与仅相机的真实取流烟测见 `docs/remaining_issues_verification.md`；带负载FPS/帧龄、真实相机断流与USB复位、IMU中断、下位机保持/制动/开火未验证。

### 4.8 海康 ARM64 SDK 运行库

- **仓库自带版本**：`io/hikrobot/lib/arm64` 随源码提供完整 MVS 4.9.0.3 运行库，共21个文件（约37 MB）；主库 `libMvCameraControl.so` 为7,581,792字节，SHA-256 `ececf9cb95df1ed5346bbf8f695744281050131f429990fd749d1cba8c0a335f`，与真机 `/opt/MVS/lib/aarch64/libMvCameraControl.so.4.9.0.3` 一致。提交 `4fd1aa5` 从原Jetson仓库 `8392f7a` 同步了这套文件，包括 `libMvUsb3vTL.so` 等USB传输、wrapper和producer配套库。
- **旧库现象与原因**：旧分支只有2024年的单个6,605,874字节主库（SHA-256前缀 `2bea133648d08216`），缺少配套库；在MV-CS004-10UC真机上，清除非登录环境后 `MV_CC_EnumDevices` 反复返回 `0x80000006`（资源申请失败）。显式令动态链接器选择系统4.9库后可以枚举并采图，说明失败来自随程序优先加载的旧SDK，不是本次相机队列/恢复源码引入。
- **不要只换主库**：部署或更新时须保留整套21个库及其可执行位，不能把旧主库或旧配套库与新版本混用。`io/CMakeLists.txt` 将 `io/hikrobot/lib/arm64` 加入链接目录并形成构建产物的RUNPATH；新构建优先解析到源码树内新版主库。移动独立可执行文件时需同时带上整套库或保证目标机已装同版MVS并用环境选择正确路径。
- **环境优先级**：原真机的 `/etc/profile`、`~/.profile`、`~/.bashrc` 还导出了 `MVCAM_SDK_PATH=/opt/MVS`、`MVCAM_COMMON_RUNENV=/opt/MVS/lib`、`MVCAM_GENICAM_CLPROTOCOL=/opt/MVS/lib/CLProtocol`、`ALLUSERSPROFILE=/opt/MVS/MVFG` 和 `LD_LIBRARY_PATH=/opt/MVS/lib/aarch64:$LD_LIBRARY_PATH`。这些变量会令系统库优先；修复验收在非登录SSH环境中不依赖这些导出或手动 `LD_LIBRARY_PATH`，直接使用提交自带的新版运行库。诊断时用 `readelf -d <可执行文件> | grep RUNPATH` 和 `ldd <可执行文件> | grep MvCameraControl` 核实实际加载路径。
- **验证边界**：真实相机烟测只启动 `camera_test -c=configs/mvs.yaml`，不打开云台串口、不使能摩擦轮、不发送开火；它验证枚举、取流转换和析构，不替代带检测/规划负载的整机门禁。

### 4.9 PlotJuggler 离线 CSV 日志（`auto_aim_debug_mpc`）

- **开关与位置**：配置 `telemetry_log`（缺省 `true`）开启/关闭，`telemetry_log_dir`（缺省 `logs/telemetry`）指定相对运行目录的根目录。每次运行新建 `<telemetry_log_dir>/<YYYY-MM-DD_HH-MM-SS>/`，同秒重名自动追加 `-2` 等后缀，写 `camera.csv` 与 `control.csv`。启动日志打印两个文件的绝对/运行相对路径，正常退出日志打印 `saved: path=... written=... dropped=...`。目录不会自动清理，长时间运行要自行归档/删除旧批次。
- **格式与对齐**：标准逗号分隔文本，首行ASCII表头，classic locale、完整double往返精度、LF换行；所有数据列为数值，布尔为0/1，缺失目标EKF值为`nan`，缺失年龄为`-1`。两文件共用以记录器创建时刻为起点的`steady_clock`，`t_s`/`frame_t_s`单位为秒，其余耗时列后缀`_ms`为毫秒；导入PlotJuggler后把`t_s`设成共同X轴即可对齐同一时刻的采集、规划和云台数据。实时UDP `Plotter`仍照旧工作，不写文件。
- **`camera.csv`（每处理一帧一行，17列）**：`t_s, frame_t_s, age_ms, camera_read_ms, gimbal_q_ms, detect_ms, track_ms, draw_ms, display_ms, ui_ms, loop_ms, raw_detections, kept_detections, target_count, target_last_id, tracker_state, displayed`。
  - `frame_t_s`为相机交还时间戳相对共同起点；`age_ms`为该时间到跟踪完成；`camera_read_ms`=camera.read，`gimbal_q_ms`=gimbal.q插值，`detect_ms`=YOLO，`track_ms`=tracker.track，`draw_ms`=调试绘制，`display_ms`=resize/imshow/waitKey，`ui_ms`=draw开始到显示完成，`loop_ms`=整帧处理。非显示帧`displayed=0`且`display_ms=ui_ms=0`；即使关闭显示，检测、跟踪、raw/kept仍照常记录。
  - `raw_detections`是送入tracker前的框数，`kept_detections`是tracker处理后的列表数，`target_count`是本帧返回目标数；`target_last_id`无目标为-1。`tracker_state`：0=lost，1=detecting，2=tracking，3=temp_lost，4=switching。
- **`control.csv`（规划线程每次迭代一行，含输入不新鲜的NO FRAME期间，47列）**：`t_s, frame_t_s, frame_age_ms, imu_age_ms, inputs_fresh, gimbal_valid, gimbal_yaw, gimbal_yaw_vel, gimbal_pitch, gimbal_pitch_vel, bullet_speed, state, plan_ms, loop_ms, planner_control, target_present, plan_yaw, plan_yaw_vel, plan_yaw_acc, plan_pitch, plan_pitch_vel, plan_pitch_acc, target_yaw, target_pitch, yaw_error, pitch_error, fire_candidate, physically_aligned, fire_wait_active, fire, fric_on, fired, target_name, target_type, target_last_id, target_jumped, target_x, target_vx, target_y, target_vy, target_z, target_vz, target_a, target_w, target_r, target_l, target_h`。
  - `frame_age_ms`/`imu_age_ms`是该规划迭代采用输入时的年龄，缺失-1、时钟倒退可为负；`inputs_fresh=0`表示任一输入不新鲜。云台角/角速度单位rad、rad/s，`gimbal_valid`为遥测结构当前有效标志。
  - `bullet_speed`为本次有目标迭代实际传入Planner的规范化弹速，单位m/s：有限值小于10或大于25时改为22，范围内及`nan`保持原样。没有调用真实目标规划的HOLD/SEARCH/NO FRAME记0，不表示采用0 m/s或默认22的规划；有目标但弹道无解时仍记录实际传入的有效值。该规则由Planner与调试入口共用，原始遥测值不再直接写进此列。
  - `state`为最终控制阶段：0=NO FRAME，1=HOLD，2=SEARCH，3=TRACK。`plan_ms`只含有目标时`planner.plan(target)`调用，`loop_ms`为规划迭代到发送完成的耗时。`planner_control`是搜索接管前的规划器control；`plan_*`、`target_yaw/pitch`、最终`fire/fric_on`是实际下发/搜索生成的最终值；`fire_candidate/physically_aligned`是加云台误差和连续稳定门控前的候选/对准，`fire_wait_active`表示连续收敛计时中，`yaw_error/pitch_error`为绝对角误差rad。
  - NO FRAME行：`inputs_fresh=0,state=0,target_present=0,plan_ms=0`，六轴云台实测字段保留当时遥测快照，`plan_*`/`target_yaw/pitch`/所有fire/fric字段记0，`yaw_error/pitch_error`和目标EKF列记`nan`，目标类别/ID记-1。这些零是安全门控值，不代表当时有有效目标。
  - `target_name`沿用ArmorName枚举：0=one,1=two,2=three,3=four,4=five,5=sentry,6=outpost,7=base,8=not_armor；`target_type`：0=big,1=small；`target_last_id`无目标-1，`target_jumped`布尔。`target_present=1`时最后11列为`Target::ekf_x()`依次`[x,vx,y,vy,z,vz,a,w,r,l,h]`：位置m、速度m/s、转角a/角速度w为rad、rad/s、半径/长度差/高度差r,l,h为m；无目标时这11列为`nan`。
  - `fired`沿用旧Plotter定义，只是遥测`bullet_count`比上轮增加；当前0x5A遥测该计数固定0，因此不能当真实发弹计数，也不能用`fire/fric_on`日志证明实车已经发弹。
- **低开销与丢行**：每文件容量8192行的有界队列，生产者把遥测行写在栈上定长数组（17/47列）并直接复制入队，不构造逐行`std::vector`；独立的矩阵/字符串读仍可能分配，但限制在该记录器自己的异常边界内。队列满、非法列数、`disable`/`finish`后的新行计入`dropped`；磁盘慢时绝不阻塞相机/规划线程，独立写线程约每100ms或256行flush。入队分配失败只丢该行；行构造、EKF复制或启动时列名/记录器分配失败则告警并仅停用该文件，控制循环继续。写线程异常、`write`失败、`flush`失败或`close`失败都会置位`write_failed`、清空不再接收的队列并退出，最终日志只显示`write failed`和written/dropped，不显示`saved`。
- **统计口径**：`rows_written`只统计已成功`flush`并提交的行；最后尾批还必须`flush`成功且`close`成功后才计入。送入流缓冲但尚未flush的行不算written；写/flush/close失败或写线程异常时，这些未提交行连同当前批剩余和队列中未取行全部转入`rows_dropped`。正常成功关闭时`written`等于各CSV数据行数、`written+dropped`等于提交记录总数；失败时文件可能已有部分/未提交尾行，这些字节不代表可信记录，不能只按物理文件行数判断完整，也不承诺断电或SIGKILL后的尾部。突然断电/SIGKILL可能丢失尚未flush的缓冲尾批。日志创建/open失败只告警，不改变控制输出。
- **验证边界与用途**：这组CSV用于离线复盘检测/跟踪耗时、帧龄、云台跟踪误差、MPC目标/输出、HOLD/SEARCH、开火门控和EKF状态；它不是新的安全认证或实时闭环，也不替代文本`stats`日志。新增记录器的标准库测试与实际验证边界见`docs/remaining_issues_verification.md`第7节。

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
| 画面不卡但云台一直按旧方向动/开火 | 叠加层是否`NO FRAME`、`frame_age_ms`、`frame_fresh`、IMU `stamp` 与 `control`/`engaged` | 只调搜索或开火阈值；旧帧不能参与控制 |
| 相机日志频繁 `Reset usb` 或偶发无图 | 连续 `MV_E_NODATA` 次数、是否已成功 `StartGrabbing`、取图/转换/释放返回码 | 一超时就复位USB，或未验证根因就宣称断流消失 |
| 4 rad/s跟不上 | 下位机USB限速、总延迟、换板、飞行时间 | 只提高 `max_yaw_acc` |
| 目标切换来回跳 | 候选确认帧数、优先级、边缘预切换 | 把 `min_detect_count` 无脑改大 |
| 有候选但不发射 | 真实姿态误差、稳定时长、固件是否消费fire位 | 只降低 `fire_thresh` |
