# RoboMaster 哨兵自瞄上下位机联调交接文档（Windows 续调版）

> **日期**：2026-12-29  
> **目标**：从 Ubuntu 端平滑交接到 Windows 端（Keil MDK 下位机调试/烧录 + SSH 操控 Jetson + PlotJuggler 实时看曲线），继续完成摩擦轮联调、静止靶弹道精校与旋转靶动态预测调参。

---

## 1. 环境与仓库全景

| 节点 / 仓库 | 位置 / 地址 | 当前版本 / 状态 | 备注 |
|---|---|---|---|
| **上位机源码（GitHub）** | `https://github.com/SIT-OneToThree/sp_vision_25_kaiwu` | `main` (`5578596`) 基于上游 `TongjiSuperPower/sp_vision_25` `main` (`bd9f5e7`) | 实车 2026-12-14 手眼标定在 `configs/standard3.yaml`（**不是** `configs/sentry.yaml`） |
| **Jetson Orin Nano Super** | `ssh paimiomio@10.118.198.55`（或 `paimiomio.local`，密码 `062858`） | 独立纯净工作目录：**`~/sp_vision_25_kaiwu_main`** | 基于 `main` (`5578596`) 搭建并编译验证；**未改动**队友原有目录 `~/sp_vision_25` |
| **下位机固件（GitHub）** | `https://github.com/SIT-OneToThree/sentry_ctrl` | `main` **`115f883`**（已 push 到 GitHub） | STM32F407 C 板，Keil MDK 工程；`115f883` 修复了 DBUS 离线时视觉发射被 `GIMBAL_ZERO_FORCE` 误拦停 |
| **Linux 开发机** | `/home/whiper/ros_ws/sp_vision_25_kaiwu`、`/home/whiper/sentry_ctrl` | 均干净 | 机器人 URDF 在 `/home/whiper/27sentry_corrected_ros2.zip` |
| **硬件外设（Jetson 上）** | 串口 `/dev/gimbal -> /dev/ttyACM0`<br>相机 `Hikrobot MV-CS004-10UC` (`2bdf:0001`, 720×540) | 均已在线实测通过 | 通信协议为 `0x5A` 小端二进制帧（50 Hz 遥测） |

---

## 2. 已完成并实机验证的成果（可直接信任的结论）

### 2.1 手眼标定与坐标系：精度极高
- `main` (`5578596`) 中 `configs/standard3.yaml` 的 2026-12-14 标定参数已实机复核：
  - 内参（720×540，重投影误差 `0.0621 px`）：`fx=889.35, fy=897.00, cx=363.24, cy=252.84`
  - 外参：`R_camera2gimbal`（安装偏角 `yaw 0.61°, pitch 5.19°, roll 0.24°`），`t_camera2gimbal = [0.1142, -0.0145, 0.0965]`
  - C 板安装在相机正后方约 5 cm、下方约 2 cm，**随 Pitch 1:1 联动**。
- 实测静态左/中/右三点世界系目标角漂移仅 **`0.04°`**，0.8 Hz 动态正弦下世界系目标角标准差 **`0.23°`**。

### 2.2 重大 Bug 修复：`Gimbal::q(t)` 1.8 秒滞后导致 1.63 Hz 自激振荡
- **根因**：`tools::delta_time(t_a, t_b)` 计算的是 `t_a - t_b`（负值 `-0.02 s`），因此 `io/gimbal/gimbal.cpp` 中 `if (t_ab <= 1e-9) return q_a;` 每次恒成立，FIFO 队列无法排空，`q(t)` 落后真实云台姿态超过 **1.8 秒**，把静止靶算成反相剧烈晃动的假目标，引起 1.63 Hz 发散振荡。
  - **注意**：GitHub 上的 `fix/sentry-tracking-prediction` 和 `fix/multi-target-fallback` 分支中**同样存在这个 `delta_time` 符号 Bug**，后续合并代码时切勿回退该修复。
- **修复**：已在 Jetson `~/sp_vision_25_kaiwu_main/io/gimbal/gimbal.{hpp,cpp}` 改为基于 `std::deque` 的无损时间轴 SLERP 历史缓冲。
- **修复后实测（静止红 3，距离 1.65~1.71 m，Jetson CPU 32~35 FPS）**：
  - 910/910 帧 100% 锁定，**0 次 EKF 发散**，**0 次 0x5A CRC 报错**；
  - Yaw 闭环稳态误差均值 **`+0.12° ~ +0.24°`**，标准差 **`0.01°`**，峰峰值 **`0.15° ~ 0.20°`**。

### 2.3 URDF 惯量 + 实机云台动力学辨识结果
- **URDF 转动惯量**：Yaw 总质量 `2.165 kg`，总惯量 `J_yaw ≈ 0.0523 kg·m²`（GM6020 峰值 1.2 N·m 对应理论最大角加速度 `22.9 rad/s²`）；Pitch 总惯量 `J_pitch ≈ 0.00247 kg·m²`。
- **实机阶跃/扫频实测**：
  - Yaw `+0.60 rad` 阶跃：峰值速度 `2.61 rad/s`，峰值加速度 **`26.6 rad/s²`**（与 URDF 理论吻合 → `configs/sentry_main.yaml` 已将 `max_yaw_acc` 从 `50` 调整为 **`25`**）；
  - Yaw `1.0 Hz` 正弦：幅值增益 `0.860`，**闭环相位滞后 `85.1°`（等效延迟 `~236 ms`）**，主要源于下位机 `YAW_GYRO_ABSOLUTE_PID_KP = 5.0`（时间常数 200 ms）且 `0x5A` 不传速度/加速度前馈；
  - **下位机 `0x02` IMU 角速度轴序错位**：`robot_comm.c:1035` 把 `gyro[0]`（body X / roll rate）填进了 `imu.yaw_vel`，把 `gyro[2]`（body Z）填进了 `imu.roll_vel`。Jetson 视觉侧 `gimbal.cpp` 已按 `cos(pitch)*gyro_z - sin(pitch)*gyro_x` 还原真实 `gimbal_yaw_vel`；
  - **下位机 `0x01` 160B 四轮诊断包**：Jetson 侧已把 `ROBOT_COMM_MAX_DATA_SIZE` 从 `80` 提高到 `200`，彻底消除每 50 ms 一次的假 CRC 报错。

### 2.4 Pitch 重力下垂现象与现状
- Pitch 枪管前重，下位机外环 `PITCH_GYRO_ABSOLUTE_PID_KI = 0`、内环 `PITCH_SPEED_PID_MAX_IOUT = 3000` 且无重力前馈，实测抬头静止稳态下垂约 **`+14.4° ~ +18°`**。
- **当前临时方案**（Jetson `configs/sentry_main.yaml`）：已将 `pitch_offset` 设为 `14.5°`（加上 `camera_muzzle_vertical_offset_m: 0.085`），实测锁 1.71 m 静止红 3 时实际 `imu_pitch = +4.03°`（理论水平命中角约 `+0.6°`，略低约 3°）。
- **推荐根治方案（Windows 改下位机时顺手做）**：在 `sentry_ctrl/application/gimbal_task.c` 的 Pitch 电流输出叠加重力前馈 `PITCH_GRAVITY_FF * arm_cos_f32(absolute_angle)`（实测所需前馈码值大约在 `5000 ~ 7000` 区间，可从 `3000` 逐步往上加看静差归零），再把视觉侧 `pitch_offset` 改回 `0°` 附近。

---

## 3. 当前阻塞点：摩擦轮不转（Windows Keil 首要排查清单）

> **现象**：烧录 `sentry_ctrl` `main` (`115f883`)、遥控器离线状态下，Jetson 连续发送 `5.5 s` 的 `0x01` 帧（`control=true`, `fric_on=1`, `fire=1`，云台正常锁定红 3），但**摩擦轮完全没动**。

### 最核心线索（先核对硬件接线与 CAN/PWM 模式！）
查看 `sentry_ctrl` 提交历史发现：
- `63ba799`（12月14日）之前：摩擦轮走 **TIM1 CH1/CH3（Pin-C1 / Pin-C3）开环 PWM**（见仓库内 `摩擦轮通讯方式分析.md`）；
- `bfd57d3`（12月25日）之后：代码把摩擦轮改成了 **CAN2 总线 C620 电调 ID 3 / ID 4（`0x203` / `0x204`）速度闭环**，并在 `shoot.c:278` 加入了离线强停逻辑：
  ```c
  uint8_t fric_is_offline = (toe_is_error(FRIC_MOTOR1_TOE) || toe_is_error(FRIC_MOTOR2_TOE));
  if (fric_is_offline) {
      shoot_control.shoot_mode = SHOOT_STOP;
      ...
  }
  ```
**如果实车摩擦轮电调当前仍是 PWM 线接在 Pin-C1/C3、或者 CAN2 上 ID 不是 3/4、或者 CAN2 线/供电未接通，固件会判定 `fric_is_offline == 1` 并每毫秒把状态锁死在 `SHOOT_STOP`！**

### Windows Keil 在线调试 5 分钟定位步骤
接上 ST-Link / DAP-Link，进入 Debug Live Watch，观察以下 **6 个变量**（同时让 Jetson 跑一次短点射命令）：

| 序号 | Keil Watch 表达式 | 预期正常值（Jetson 发 `fric_on=1` 时） | 异常时的直接结论与修法 |
|---|---|---|---|
| 1 | `latest_shoot_cmd.fric_on` / `latest_shoot_cmd.fire` / `latest_shoot_cmd_valid` | `1` / `1`（5.5s后） / `1` | 若为 `0`：检查 `robot_comm.c:parse_command()` 是否收到 `0x01` 或 `gimbal.pitch/yaw` 是否被限幅丢弃 |
| 2 | `error_list[DBUS_TOE].error_exist` | `1`（遥控器离线） | 若为 `0`：接收机仍在发帧（或遥控未真断联），`shoot.c:256` 不会让视觉接管 |
| 3 | `gimbal_behaviour` | `0` (`GIMBAL_ZERO_FORCE`) | 若为 `2` (`GIMBAL_CALI`)：云台卡在校准态，`gimbal_cmd_to_shoot_stop_allow_jetson()` 会拦停射击 |
| 4 | **`error_list[FRIC_MOTOR1_TOE].error_exist`**<br>**`error_list[FRIC_MOTOR2_TOE].error_exist`** | **都必须为 `0`（在线）** | **【头号嫌疑】若任一为 `1`**：说明 CAN2 没收到 `0x203`/`0x204` 反馈！核对：① 摩擦轮是否接在 CAN2；② C620 ID 是否为 3 和 4（`CAN_receive.h` `FRIC_ESC_ID1/2`）；③ 或者实车其实还是 PWM 接线（需改回 `bsp_fric.c` TIM1 PWM 或接回 CAN2） |
| 5 | `shoot_control.shoot_mode` | `0(STOP)` -> `1(READY_FRIC)` -> `2(READY_BULLET)` -> `5(CONTINUE_BULLET)` | 若停在 `1` 不进 `2`：看 `shoot_control.fric1_ramp.out`（需 `>=1500`）和 `motor_fric[0/1].speed_rpm`（需乘方向 `FRIC_MOTOR1_DIR=1`, `FRIC_MOTOR2_DIR=-1` 后 `>= 4167 rpm`，注意转向是否写反！） |
| 6 | `shoot_control.fric_current[0]` / `[1]` | 非零电流（如 `±1000~6000`） | 若有电流但轮不转：查电调供电、CAN2 发送或 `CAN_cmd_friction` ID 槽位 |

> 也可以先打开遥控器，用**遥控器右拨杆中/上**试一下摩擦轮现在能不能转：
> - 如果遥控器也转不了 → 100% 是上面第 4 项（摩擦轮 CAN2 ID / 供电 / 仍为 PWM 接线问题）；
> - 如果遥控器能转、仅视觉转不了 → 重点看第 1、2、3 项（以及确认确实编译烧录了 `115f883` 的新 `.hex/.axf`）。

---

## 4. Jetson 端文件与一键命令（Windows PowerShell / SSH 直接用）

Jetson 工作目录：`/home/paimiomio/sp_vision_25_kaiwu_main`

### 本轮在 Jetson 上做的关键文件清单
- `configs/sentry_main.yaml`：完整保留 2026-12-14 手眼标定与内参，`device: CPU`、`exposure_ms: 5.0`、`min_confidence: 0.7`、`min_detect_count: 1`、`camera_muzzle_vertical_offset_m: 0.085`、`max_yaw_acc: 25`、`pitch_offset: 14.5`、`auto_fire: false`（安全默认禁发）。
- `io/gimbal/gimbal.{hpp,cpp}`：修复 `q(t)` `delta_time` 符号 Bug（改 `deque` SLERP）、提高 `ROBOT_COMM_MAX_DATA_SIZE=200`、修正 `yaw_vel` 轴映射、支持 `send_5a(..., fric_on)`。
- `io/hikrobot/hikrobot.hpp`：改为容量 1 覆盖队列消除旧帧堆积，并使用 MVS 4.9.0.3 ARM64 库。
- `tasks/auto_aim/target.{hpp,cpp}` & `planner/planner.{hpp,cpp}`：合入平衡步兵越界保护、单板防误判发散、`camera_muzzle_vertical_offset_m` 与 `auto_fire` 支持。
- `src/auto_aim_debug_mpc.cpp`：支持 `--headless`、`--no-control`、`--allow-fire`、`--spinup-s=5.5`、`--burst-ms=700`、`--init-pitch=-0.28`、`--save-snap=/tmp/snap.jpg`、`--plot-host=<IP>`、`--plot-port=9870`。
- `scripts/plotjuggler_ros2_bridge.py` & `scripts/run_autoaim_headless.sh`：无界面一键启动 + ROS 2 `/autoaim/telemetry` 转发。

### 常用运行命令（在 Jetson 终端中执行）

```bash
# 1. 纯观测模式（不动云台、不开火，只看识别/EKF/曲线）
~/sp_vision_25_kaiwu_main/scripts/run_autoaim_headless.sh configs/sentry_main.yaml --no-control

# 2. 闭环跟踪模式（动云台、严格禁开火；--init-pitch=-0.28 用于启动抬头寻靶）
~/sp_vision_25_kaiwu_main/scripts/run_autoaim_headless.sh configs/sentry_main.yaml --init-pitch=-0.28

# 3. 受控短点射弹道校准（锁靶0.8s -> 摩擦轮预热5.5s -> 拨弹700ms -> 自动停火关摩擦轮）
timeout -s INT 14 ~/sp_vision_25_kaiwu_main/scripts/run_autoaim_headless.sh configs/sentry_main.yaml \
  --init-pitch=-0.28 --allow-fire --spinup-s=5.5 --burst-ms=700 --save-snap=/tmp/shot_snap.jpg
```

---

## 5. Windows 端用 PlotJuggler 远程看自瞄曲线（两种方式）

### 方式 A：UDP 直连（Windows 最简单，无需安装 ROS 2！）
`auto_aim_debug_mpc` 内置同济原生 `tools::Plotter`，直接把 JSON 发到 Windows 的 UDP `9870` 端口即可：
1. 查一下 Windows 在同一局域网的 IP（如 `10.118.198.xxx`，注意 Windows 防火墙放行 UDP 9870）；
2. Jetson 端启动时加上 `--plot-host=<Windows_IP>`：
   ```bash
   ~/sp_vision_25_kaiwu_main/scripts/run_autoaim_headless.sh configs/sentry_main.yaml \
     --init-pitch=-0.28 --plot-host=10.118.198.xxx --plot-port=9870
   ```
3. Windows 打开 PlotJuggler -> 左侧 **Streaming** 选 **UDP Server** -> 端口填 `9870`，协议选 **JSON** -> 点击 **Start**，即可直接拖出以下关键曲线：
   - **Yaw 跟踪**：`target_yaw` / `plan_yaw` / `gimbal_yaw`、`yaw_err`、`plan_yaw_vel` vs `gimbal_yaw_vel`
   - **Pitch 跟踪**：`target_pitch` / `plan_pitch` / `gimbal_pitch`、`pitch_err`
   - **目标 EKF 与性能**：`w`（目标转速 rad/s）、`target_z`、`fire`、`control`、`fps`、`detect_ms`、`armor_count`

### 方式 B：局域网 ROS 2 / Foxglove 桥（Linux PC 上已验证）
- Jetson 自动发布 `/autoaim/telemetry`（`sensor_msgs/msg/JointState`，FastRTPS）；
- 布局文件已保存在 Linux PC：`/home/whiper/ros_ws/sentry_autoaim_ros2_layout.xml`。

---

## 6. 接下来在 Windows 端的推荐推进顺序

1. **解决摩擦轮起转**：按第 3 节 6 个 Keil Watch 变量定位（优先确认摩擦轮是 CAN2 ID 3/4 还是 PWM，以及转向 `FRIC_MOTOR1_DIR/2_DIR`）。
2. **（强烈推荐顺手修）下位机加 Pitch 重力前馈**：在 `gimbal_task.c` 给 Pitch 叠加重力前馈消除 `+14°` 静差，同时把 `configs/sentry_main.yaml` 里的 `pitch_offset` 回调到 `0°` 附近。
3. **静止红 3 短点射精校弹道**：跑第 4 节命令 #3，根据 1.7 m 处落点微调 `yaw_offset`（每偏 3 cm ≈ 1.0°）与 `pitch_offset`。
4. **旋转红 3 动态预测调参**（先不加 `--allow-fire`）：
   - 让红 3 旋转，在 PlotJuggler 看 `w` 是否平稳收敛；
   - 观察 `gimbal_yaw` 相对 `target_yaw` 的相位滞后，逐步增大 `low_speed_delay_time`（从 `0.0` -> `0.05` -> `0.10` -> `0.15` s，抵消下位机 ~230 ms 闭环滞后）；
   - 观察换板拐点处是否超调，必要时微调 `max_yaw_acc`（当前 `25`）和 `fire_thresh`（当前 `0.0035`）；
   - 也可以同步在下位机适度提高 `YAW_GYRO_ABSOLUTE_PID_KP`（当前 `5.0` 偏软）以缩短云台响应时间。
5. **整理回合代码**：实机调稳后，把 Jetson `~/sp_vision_25_kaiwu_main` 中的干净改动（尤其是 `Gimbal::q(t)` 修复、`ROBOT_COMM_MAX_DATA_SIZE`、`sentry_main.yaml`）整理提交回 `SIT-OneToThree/sp_vision_25_kaiwu` 仓库。
