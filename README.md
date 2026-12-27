# rust_vision_kaiwu

这是 `sp_vision_25_kaiwu` 自瞄内核的独立 Rust 重写，位于原仓库之外。它不链接原 C++ 代码或原生推理/相机库，可在没有相机、OpenVINO、OpenCV、Eigen、ROS 2 的 Windows 本机运行确定性测试。源码核是离线可测试实现，**不是已经实车验证的自主发射安全系统**。

## 范围

本轮覆盖：检测结果 → 相机投影/位姿 → 多兵种 EKF → 跟踪/优先级/丢失 → 规划/MPC → 火控 → 搜索/安全输出，以及 ASCII 与 `0x5A` 通信帧的纯 Rust 编解码。Aimer 保留为可独立调用的库组件，运行时火控只判定实际将下发的 Planner 输出，避免两套选板各自演化。

没有移植：模型推理与图像检测器、工业相机 SDK 驱动、真实串口线程、ROS 2、标定/录制/UI、打符和全向感知策略。输入边界是归一化检测结果（四角点、类别、置信度）；这里不加载 ONNX 权重，也不报告真实命中率或相机 FPS。详见 [验证边界](docs/verification.md)。

## 目录

```
crates/vision-core     逻辑时间/时效、角度与四元数、EKF、弹道
crates/vision-autoaim  YAML 配置、装甲板、PnP、Target、Tracker、Aimer、Shooter、Searcher、Planner/MPC
crates/vision-io       ASCII 与 0x5A 控制/IMU 帧、CRC、流切分
crates/vision-runtime  AutoAimEngine、确定性合成传感器和场景
crates/vision-cli      simulate 命令和 JSONL 报告
configs/demo.yaml      从参考项目复制的配置兼容样本
configs/simulation.yaml 合成验收配置：在 demo 基础上显式设 max_yaw_vel=8、max_pitch_vel=6
docs/verification.md   实测结果、命令和未验证边界
```

## 本地运行

在 PowerShell 中：

```powershell
cd D:\RoboMaster\rust_vision_kaiwu
$env:Path = "$HOME\.cargo\bin;$env:Path"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --all-targets --locked
cargo run --release --locked -p vision-cli -- simulate --scenario all --out target/acceptance.jsonl
```

在 Bash 中把工具链目录加到 `PATH` 后运行相同 Cargo 命令即可。本次验证的是 `rustc 1.101.0` / `cargo 1.101.0`（`x86_64-pc-windows-gnu`）；`rust-toolchain.toml` 跟随 stable，`Cargo.toml` 的 `rust-version` 记录最低版本，`Cargo.lock` 锁定依赖。

`simulate --scenario` 取 `static`、`moving`、`spinning`、`loss_recovery`、`safety`、`auto_fire_disabled`、`low_confidence`、`long_gap_recovery` 或 `all`。默认配置是 `configs/simulation.yaml`。未指定 `--out` 时打印每条控制 tick 的 JSON；指定 `--out` 后文件写 JSONL，标准输出只打印摘要。输出先完整写入同目录临时文件并同步，再用重命名替换；未知场景、配置无效或输入输出同一路径不会截断已有文件。替换过程并非崩溃级原子事务：若恰在移除旧报告与重命名之间进程终止，目标文件可能缺失或仅留下临时文件。契约失败或必要行为缺失返回非零退出码。`--quiet` 抑制默认 JSON 输出，`--config <path>` 选择同键名 YAML。

## 库入口

`vision_runtime::AutoAimEngine::step(now, mode, telemetry, frame)` 是主要入口。时间、图像采集时刻、遥测时刻均为显式纳秒逻辑值，引擎不调用系统时钟。`vision_autoaim` 的各组件也可单独使用：EKF 的 `predict(F,Q,f)` 会真正计算 `F*x` 后再调用只做角度归一化的 `f`；需要把处理时刻推进到 `now` 的 Aimer（`to_now=true`）若 `now` 早于帧时刻返回无控制，Planner 在 `now` 早于帧时刻同样拒绝；有界 MPC 返回实际积分轨迹或失败，不返回内部 ADMM 分裂副本。

配置保留参考 YAML 的字段名和单位（如 `yaw_offset` 为度、内部转为弧度；矩阵按行优先九元组）。加载器按 yaml-cpp 语义让可读取的顶层同名键最后一项生效，并落实 `min_confidence`：仅 `confidence > min_confidence` 的检测进入求解/EKF。计数、mode、timeout 先做范围检查再转换；mode 只接受整数 `1`/`2`，timeout 必须转为正数且不超过 `i64::MAX` 纳秒，极小 timeout 舍入到 0 ns、整数溢出、错误类型和非有限值均返回带字段名的错误。

## 安全语义

- 仅 `AutoAim` 模式接管。缺少遥测/图像、遥测或图像超时/未来、零尺寸帧、非法或超出支持范围的弹速时，清空跟踪、搜索、火控和规划状态并输出全零安全计划。全局 `now`、遥测时刻和图像时刻各有单调高水位；时钟或样本回退（包括仍处于 300 ms 窗口内的旧帧/旧遥测）进入 `clock_regression` / `sample_time_regression`。高水位不会被故障复位清除。
- 从未确认过目标时（包括启动即空帧或始终低置信度）保持 `no_confirmed_target`，`control=false`，不接管也不搜扫。曾确认跟踪后，丢失或有效目标暂时不可解转入搜索器：从最后一次成功规划起先保持 2 s（按整数纳秒精确比较），再连续反向整周扫 yaw、以实测 pitch 为中心正弦摆动；保持/搜索始终 `fire=false, fric_on=false`。
- 跟踪确认前不控制。最终开火同时要求 `auto_fire`、有上一条真实受控计划、当前计划与上一条的两轴命令稳定、当前实测 yaw **和 pitch** 都对齐同一条**即将下发的 Planner 计划**、规划器误差门控通过。首条受控命令只建立历史，绝不开火；报警/丢锁/不可解/重置清空历史。即使一帧因 200 ms 以上间隔使 Tracker 仍见目标却退回 Detecting，Engine 在确认期间也清空规划/搜索/火控历史，重新确认后仍须从新首条命令开始。角度稳定差与对齐差使用最短角，跨越 ±π 不会误禁火。
- PnP 使用修正为局部 [X,Y,Z] 约定的 DLT 初值加 LM 重投影；最多 40 步，最终解须有限、相比初值有改善且 **RMS ≤1.25 px、最大重投影误差 ≤3 px**，否则返回失败并清除旧 `solved` 标志。去畸变逆迭代包含 `k1,k2,p1,p2,k3`。失败 PnP 或 EKF 更新失败绝不记为成功观测，不驱动控制/开火。**已知限制**：残差门只约束拟合质量，不保证受噪声扰动的单角点总能给出精确六自由度位姿；独立探针显示 5–7 px 单点误差虽被接受仍可能产生十余度朝向误差，噪声较大时也可能拒绝正常检测，需要真实角点分布标定，不能把无噪声合成精度当实车精度。
- EKF 使用先验 innovation 的 NIS。通用默认门限是四自由度 95% 分位 9.487729；Target 在静止时用 99% 门限 13.276704，并按 `40*|omega_est| + 2.9*omega_est²` 随估计角速度放宽（上限 40），以容纳高速旋转的非线性残差。**统计门不是唯一安全门**：对已选同一装甲，已解算世界系位置与预测装甲中心的原始欧氏位置残差还必须 ≤ `0.4 m`；即使 NIS 因旋转而宽松，位置明显不一致的关联仍被拒绝。任一硬门失败都只记录失败，**不提交量测更新、不改 x/P、也不做协方差膨胀**，绝不计作成功测量。持续被拒的离群观测不会逐渐被同一旧轨吸收；连续失败超过 Tracker 的临时丢失容忍后旧轨被丢弃，若同一位置持续存在，只能作为全新候选重新确认，而不是对旧状态的 EKF 更新。该门控仍不是跨类别目标身份识别：物理位置/残差合理的另一同类目标无法仅由滤波器区分；`0.4 m` 门只比较位置，不约束朝向，边界内（例如 0.10–0.40 m）的单帧位移仍会部分写入旧轨，持续一致则收敛；估计角速度约 0.64 rad/s 时统计门已到上限 40，主要靠位置硬门挡住明显错关联。真实目标在长帧间隔内单帧位移超过 `0.4 m` 也可能被当作新候选，导致短暂丢锁和重新确认延迟。失败窗口预填 100 个 false，历史失败达到 40 个可独立触发丢锁；普通丢失/拒帧也受 `max_temp_lost_count` 连续容忍约束。临时丢失恢复时清零连续丢失计数。炮塔角速度读取 `omega`（x[7]），不再误读半径；YPR 的 ±90° 奇异分支保持旋转可重建。
- 弹速由同一个 `usable_bullet_speed` 策略校验：仅接受 `10..=25 m/s`；无效值不会被静默替换成默认值，而是拒绝控制/开火。Aimer 独立入口采用同一策略。PnP 拒解、EKF 失败、MPC 不收敛或非法弹道均不产生 NaN 命令。二进制停止控制写入 quiet NaN，并强制关闭 fire/fric，让下位机释放而不是回零。

## 数值实现说明

这是独立 Rust 原生实现，不是逐位一致的 C++/OpenCV/TinyMPC 替代。PnP 合成测试只证明无噪声角点上的全姿态恢复和坏拟合拒绝，不代表真实带噪角点精度。MPC 沿用 10 ms、100 步模型及 Riccati+ADMM 分裂思路；Planner 取固定 `rho=5`、最多 5000 次迭代，同时要求原问题原始残差 <1e-9 与相邻迭代的对偶变量变化/对偶残差 <1e-12 才接受，避免第一轮投影残差为零的假收敛；未收敛返回失败。输出 `u` 在加速度箱约束及一步速度可达区间内投影，报告状态由 `x0` 和该 `u` 精确积分，因此速度/加速度有界且报告动力学一致。高 `Q` 生产尺度代表例（`q=9e6,r=1,max_acc=50,max_vel=8,ref=0.01`）的 100 步原目标代价经独立稠密有限时域法方程基准核对，允许不超过最优值 10%（实测约 8.3%）；这是唯一测试代表例的有限验收，不是全局最优或实车火控精度证明。仍无自适应 rho 或完整 KKT 最优性证书；长时间饱和才能到参考的紧约束/远参考可能安全拒解而非给出控制。每个控制分支需在实际配置上验收，不能从无约束或单组静态样例外推到实车性能。Aimer 左右射击偏置和全向候选队列仍未进入 API。

## 许可与归属

算法行为参考同济大学 SuperPower 战队 `sp_vision_25_kaiwu`（MIT），本目录的 Rust 源码为新实现。仅复用许可文本和一份配置样本；未复制模型权重、原生库或 C++ 源码。见 `LICENSE` 与 `NOTICE`。
