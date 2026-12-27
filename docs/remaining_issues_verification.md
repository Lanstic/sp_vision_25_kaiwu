# 报告遗留问题修复：改动与验证记录

基线：`fix/multi-target-fallback`，起点提交 `4dd933b`。本记录只陈述实际执行的验证；没有执行的编译、CTest 和实车项目明确标为未验证。

> 状态更新（2026-12-27）：第2、3、5节保留提交 `627011e` 刚完成时的Windows本机原始记录，其中“未编译/未实机验证”不是当前状态。同日Jetson真机编译、CTest、真实相机烟测及随后补齐MVS ARM64运行库的结果见第6节。

## 1. 改动对应关系

| 报告条目 | 本次源码改动 | 状态 |
| --- | --- | --- |
| P1-01 旧帧 | 海康相机队列改为第二模板参数 `true` 的容量1覆盖队列；采集线程退出与 `capture_stop()` 清空；Target携带/暴露相机时间，调试入口使用带采集时间的帧快照并拒绝超过300 ms的结果；ROS 2按采集时间判鲜 | 源码完成；本地仅验证队列覆盖/清理 |
| P1-02 相机恢复 | 连续3次 `MV_E_NODATA` 才结束本次采流，成功取帧清零；其他错误立即结束；阶段位控制 Stop/Close/Destroy；仅成功 `StartGrabbing` 后守护线程复位USB；Guard在构造/转换/入队异常时归还SDK缓冲 | 源码完成；假SDK/假USB测试已写入但未在本机编译运行；根因仍未定 |
| P1-03 备选接管 | 保留当前分支更快的第一帧即时接管；`tracker_test` 新增20/33/100/130 ms帧间隔矩阵，要求主目标消失后的首个可处理帧接管且不调用Searcher | 测试已写；本机无依赖未编译运行 |
| P1-04 过期控制 | 调试规划线程无首帧/帧过期/IMU无效或过期时只发 `control=false,fire=false,fric_on=false`，复位火控等待、Searcher、规划器暂存目标；ROS 2过期帧不发布新的`/cmd_gimbal_joint`位置指令并复位等待/搜索 | 源码完成；本机未编译、未做专项运行 |
| P1-05 搜索等待 | 用户确认2.0 s；`configs/sentry.yaml` 与 `configs/standard3.yaml` 显式写 `search_delay_s: 2.0`及调试时效键；ROS 2的Searcher从同一配置路径构造；新增reset/phase | 配置已解析验证；Searcher测试未在本机编译运行 |
| P2-01 诊断 | 调试入口 `WINDOW_NORMAL` 可缩放窗口与 `NO FRAME/TRACK/HOLD/SEARCH`、`raw/kept/id/next`叠加；每5 s输出fps、age、ui和既有分段平均/最大；ROS状态新增帧龄/新鲜度/预测/检测/候选/HOLD字段；只对过滤后无框限频且冷却从处理开始计时 | 源码完成；未运行UI/ROS节点 |

## 2. 本机实际验证（Windows，MSYS2 g++ 15.2.0）

环境没有 OpenCV/Eigen/yaml-cpp/OpenVINO/ROS 开发包，也没有实机访问。实际编译并运行了不依赖这些库的两个测试：

```text
g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -D_GLIBCXX_DEBUG -D_GLIBCXX_ASSERTIONS -pthread -I. tests/camera_queue_test.cpp -o /tmp/camera_queue_test_dbg && /tmp/camera_queue_test_dbg
camera_queue_test passed: overwrite 30/150/15000 -> last frame; clear drops stale frame

g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -D_GLIBCXX_DEBUG -D_GLIBCXX_ASSERTIONS -pthread -I. tests/freshness_test.cpp -o /tmp/freshness_test_dbg && /tmp/freshness_test_dbg
freshness_test passed: 0/300ms fresh, >300ms and stale/missing/backward timestamps rejected
```

两次退出码均为0；非调试断言版本同样通过。覆盖内容包括：30/150/15000次写入都只读到最后一帧；默认队列满时拒绝新值的行为未改变；`clear()`后20 ms超时读不到旧值、下一次push可唤醒并得到新帧；无时间戳不被当新鲜；0 ms和恰好300 ms有效、300 ms+1 us失效；时钟倒退、零/负/NaN/无穷阈值不误判为新鲜。

配置解析使用 PyYAML 实测：`configs/sentry.yaml`、`configs/standard3.yaml` 均可解析，`search_delay_s=2.0`、`frame_timeout_s=0.3`、`imu_timeout_s=0.3`。`git diff --check` 退出0。对修改的C++/头文件做了括号平衡扫描，均balanced；这只是文本检查，不等于编译通过。

## 3. 提交627011e时的未验证项（Windows本机）

- **完整构建与链接全部未执行**：没有项目依赖。所有涉及 Target/Eigen、OpenCV、YAML、OpenVINO、rclcpp 的改动均未编译，包括自动目标/规划/Searcher/时序测试和假SDK测试。
- **以下已写或已扩展的 CTest 未在本机运行**：`searcher_test`、`tracker_test`、`target_update_balance_test`、`camera_queue_test`（CMake目标）、`freshness_test`（CMake目标）、`hikrobot_recovery_test`。其中假SDK/假USB测试仅在 `CMAKE_SYSTEM_NAME == Linux` 注册；它用真实 `io/hikrobot/hikrobot.cpp` 加替代的MVS/libusb函数验证报告列出的七类场景，但本机无法编译验证该测试代码本身。
- **未部署、未重编译 Jetson 可执行文件、未启动任何实车/相机/串口程序**。没有带负载FPS、帧龄数据，没有旋转换板、断流重连、IMU中断、下位机保持或制动、自主开火、4 rad/s目标的实测结论。
- 相机 `0x80000007` 的根因未定位；本次是恢复策略与资源回收修复，不保证不再出现。
- 观察到的边界仍成立：显示图是处理图的0.5倍，窗口缩放不提高分辨率；分段最大耗时可能来自不同帧，不能直接相加；SDK交还时间戳不含曝光、设备缓存与远程桌面延迟；诊断叠加不替代实车日志；ROS 2桥接仍不创建 `/cmd_shoot`。

## 4. 在带依赖的目标机/Ubuntu上必须补跑

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --target auto_aim_debug_mpc autoaim_ros2_node tracker_test searcher_test target_update_balance_test camera_queue_test freshness_test hikrobot_recovery_test -j"$(nproc)"
ctest --test-dir build --output-on-failure -R 'tracker_test|searcher_test|target_update_balance_test|camera_queue_test|freshness_test|hikrobot_recovery_test'
```

如果目标机没有ROS 2开发环境，先构建除 `autoaim_ros2_node` 外的目标；ROS节点需另行在带 `rclcpp/std_msgs/sensor_msgs` 的环境编译。通过后按上车门禁：先空载短时启动看窗口/日志/状态字段；再记录同等负载FPS和 `frame_age_ms/pre_detect_ms/detect_ms`；再验证断流、IMU中断、旋转目标、备选接管与搜索阶段；最后在架空/清膛条件下核对下位机行为与开火。

## 5. 提交627011e时的本机验证结论

当时已实际通过：队列最新帧与清空语义、时效边界和非法阈值处理（调试断言+Werror+O1）。当时未验证：工程级编译/链接、CTest中其余目标、ROS 2桥接、UI叠加、真实相机/SDK恢复、真实IMU与下位机、实车性能与安全；这些是历史状态，后续真机结果见下节。

## 6. Jetson真机补测与ARM64 SDK修复（2026-12-27）

### 6.1 提交627011e的首次真机补测

- 通过SSH登录 `paimiomio@192.168.123.50`（Linux 5.15.199-tegra，6核，g++ 11.4.0，OpenCV 4.8.0，OpenVINO 2024.6.0，ROS Humble）。提交归档部署在独立目录 `~/vision-verify-627011e/src`，没有覆盖或修改原脏工作区 `~/sp_vision_25`（保持 `main`、38项未提交改动）。
- 真机CMake配置成功，Release构建目标全部链接成功：`auto_aim_debug_mpc`、`camera_test`、`tracker_test`、`searcher_test`、`target_update_balance_test`、`camera_queue_test`、`freshness_test`、`hikrobot_recovery_test`，并加载ROS环境构建 `autoaim_ros2_node`（3,116,608字节）。只编译，没有运行调试、云台或ROS控制节点。
- Jetson CTest：6/6通过，0失败，总耗时1.68 s（`~/vision-verify-627011e/ctest.log`）；此前Windows本机不能编译的 `hikrobot_recovery_test`、`searcher_test`、扩展的 `tracker_test` 与 `target_update_balance_test` 均在该真机实际通过。
- 首次仅相机烟测使用非登录SSH默认环境，`MV_CC_EnumDevices` 反复返回 `0x80000006`（资源申请失败），没有帧。这是提交内自带的旧单库被RUNPATH优先加载所致，来源与处理见6.2。
- 显式 `LD_LIBRARY_PATH=/opt/MVS/lib/aarch64` 选择系统MVS 4.9.0.3后，同一构建的 `camera_test -c=configs/mvs.yaml` （仅相机、无串口）成功取流10秒：共1349条FPS日志，去首条预热后1348条，均值149.87 fps，范围75.24–154.51 fps；日志显示采集线程、守护线程停止和析构正常。该次依赖外部环境覆盖，不作为修复完成结论。

### 6.2 提交4fd1aa5补齐仓库ARM64运行库

- `io/hikrobot/lib/arm64` 从原Jetson仓库干净 `HEAD`（来源提交 `8392f7a`）同步为完整MVS 4.9.0.3运行库：21个文件，约37 MB。`libMvCameraControl.so` 由6,605,874字节旧库替换为7,581,792字节新库，SHA-256 `ececf9cb95df1ed5346bbf8f695744281050131f429990fd749d1cba8c0a335f`，与 `/opt/MVS/lib/aarch64/libMvCameraControl.so.4.9.0.3` 一致；本地逐文件SHA-256与原仓库21个文件全部匹配，保留原Git模式（20个100755，主库100644）。
- 新提交归档重新部署到全新独立目录 `~/vision-verify-sdkfix/src`，重新配置构建上述8个目标及ROS节点；无编译/链接错误。未改C++源码、接口、线程或控制逻辑。

### 6.3 修复后的清环境验收

- RUNPATH为 `~/vision-verify-sdkfix/src/io/hikrobot/lib/arm64:.../mindvision/lib/arm64`。在显式移除 `LD_LIBRARY_PATH`、`MVCAM_SDK_PATH`、`MVCAM_COMMON_RUNENV`、`MVCAM_GENICAM_CLPROTOCOL`、`ALLUSERSPROFILE` 的非登录环境中运行 `ldd build/camera_test`：退出0，无 `not found`，`libMvCameraControl.so => ~/vision-verify-sdkfix/src/io/hikrobot/lib/arm64/libMvCameraControl.so`，未回落到 `/opt/MVS`。
- 同一清环境仅运行 `camera_test -c=configs/mvs.yaml` 10秒，未手动设置任何库路径：成功枚举并连续取帧，不再出现 `0x80000006`。共1348条FPS日志，去首条预热后1347条，均值 **149.86 fps**，范围 **73.96–153.26 fps**；没有 warning/error，仅见无显示环境下SDK的 `*******XOpenDisplay Fail *******` 提示，不影响采图。外部 `timeout` 按预期返回124；应用日志显示SIGINT后采集线程、守护线程及析构正常结束（`~/vision-verify-sdkfix/camera_smoke_clean.log`、`ldd_clean.log`）。
- 修复提交构建上的CTest再次6/6通过，0失败，总耗时1.58 s（`~/vision-verify-sdkfix/ctest.log`）。ROS Humble环境加载后 `ldd build/autoaim_ros2_node` 缺失库为0，海康库解析到该候选源码树；仅编译未运行。

### 6.4 结论与验证边界

已修复：仓库ARM64自带运行库版本落后/配套库缺失导致默认加载时无法枚举真实相机；新提交在非登录、无手动库路径覆盖的环境中已用真实海康MV-CS004-10UC取流验证。这里只验证相机枚举、取流、像素转换、线程退出和析构。

未验证/不应外推：带YOLO/跟踪/MPC负载的FPS与帧龄、UI叠加、真实断流重连与USB复位、IMU中断、云台闭环、下位机保持/制动、摩擦轮、自主开火或任何发射行为；全程没有打开云台串口或启动 `auto_aim_debug_mpc`/`autoaim_ros2_node`。

## 7. PlotJuggler离线CSV日志（2026-12-27）

### 7.1 实现范围

- 新增纯标准库 `tools::TelemetryCsv`（`tools/telemetry_csv.hpp/.cpp`）：每实例容量8192行、单写线程、队列满丢弃新行并计数、约每100ms/256行flush、正常退出排空、写失败隔离，固定表头/classic locale/LF/完整double精度。
- `src/auto_aim_debug_mpc.cpp` 在配置读取后创建 `camera.csv`（17列）和`control.csv`（47列），共用`steady_clock`起点`t_s`。相机线程记录耗时、raw/kept、目标ID、tracker状态/显示标志；规划线程正常路径记录年龄、云台/规划/门控/EKF全部字段，NO FRAME提前退出路径也记录。只在记录器开启且尚未写失败时构造行；控制算法、队列和发送调用顺序未改。
- `configs/sentry.yaml`、`configs/standard3.yaml` 新增 `telemetry_log: true` 与 `telemetry_log_dir: "logs/telemetry"`；列、单位、枚举和限制见 `docs/sentry_autoaim_modules_and_parameters.md` 4.9。

### 7.2 本机实际验证（Windows，MSYS2 g++ 15.2.0）

```text
g++ -std=c++17 -Wall -Wextra -Werror -O2 -g -pthread -I. tests/telemetry_csv_test.cpp tools/telemetry_csv.cpp -o /tmp/telemetry_csv_test && /tmp/telemetry_csv_test
overflow burst: written=579 dropped=19421
telemetry_csv_test passed

g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -D_GLIBCXX_DEBUG -D_GLIBCXX_ASSERTIONS -pthread -I. tests/telemetry_csv_test.cpp tools/telemetry_csv.cpp -o /tmp/telemetry_csv_test_dbg && /tmp/telemetry_csv_test_dbg
overflow burst: written=729 dropped=19271
telemetry_csv_test passed
```

两次退出码均为0。测试实际校验：精确表头与数值行顺序（含`nan`/`inf`）、double往返精度、析构/显式`finish`排空且重复调用安全、错误列数和`finish`后写入计入dropped、非法路径/空列名不崩溃并标记失败、容量1下20000行突发写入`written+dropped==20000`且文件行数=`written+1`、写入索引严格递增、同一秒连续创建运行目录返回不同路径。突发丢弃数随线程调度变化，因此没有把某个具体written/dropped值写死为断言；耗时和稳定性不代表Jetson上的实测开销。

PyYAML解析两份配置成功：`telemetry_log=True`、`telemetry_log_dir='logs/telemetry'`、`search_delay_s=2.0`、`frame_timeout_s=0.3`。

### 7.3 未验证项

- 编写并验证时Jetson `192.168.123.50` SSH连接超时，未能在目标机重新编译或运行CTest；`auto_aim_debug_mpc` 的整机编译/链接、两个CSV的真实每帧/规划行数、异步写入开销和PlotJuggler软件实际导入显示均未实测。不能把纯记录器测试通过写成整机日志功能已在真机生效。
- 按“不发射/不接管实车”的约束没有运行 `auto_aim_debug_mpc`：启动它会打开云台串口并可能使能摩擦轮/开火。因此本记录不包含真实运行产生的CSV样本、带负载帧率/帧龄、断流、IMU中断、下位机保持/制动或发射验证。
- 日志字段来源和单位来自源码审查及单元测试的表头/格式化；正式分析前仍需目标机重新编译并跑一次架空、清膛、确认不会发射的短时调试运行，检查启动路径、行数、`written/dropped`、两文件`t_s`对齐和数值单位。

### 7.4 首轮独立review发现修复与复测（2026-12-27）

首轮`logging-reviewer`只读审查确认了2项中等、3项低风险问题。7.2/7.3保留首轮基线；落盘统计口径和测试以本节为准。

- **落盘统计（中）**：`rows_written`改为只在`flush`成功后提交，最后尾批还要求`close`成功；写、flush、close失败或写线程异常时，已进缓冲但未提交的`pending_flush`、当前批剩余（含失败行）和队列剩余全部计入`rows_dropped`，停止接收并置`write_failed`，退出日志不显示`saved`。构造/open失败仍不计已接受记录。
- **异常隔离（中）**：调试入口的相机17列和规划47列（含NO FRAME）改用栈上`std::array<double,N>`，使用新增的`record(const double*, size_t) noexcept`；Eigen/字符串读取、列构造和入队分配均受对应记录器的try/catch保护，失败告警并停用该文件，控制循环继续。启动时创建列名/记录器的`bad_alloc`也只关闭对应日志。
- **时间轴回归（低）**：规划线程恢复独立的`runtime_t0=steady_clock::now()`，旧UDP `data["t"]`、`last_plan_stats`和统计窗口不再从更早的CSV `telemetry_epoch`起算；该钟仅用于CSV。
- **有效弹速（低）**：`auto_aim::normalize_bullet_speed`成为Planner与调试入口共用的唯一规则（小于10或大于25改22，范围内及NaN原样）。有目标调用Planner时记录实际传入的规范化值；未调用真实目标规划的HOLD/SEARCH/NO FRAME记0。`docs/sentry_autoaim_modules_and_parameters.md`4.9同步更新列义、统计口径、异常隔离和低开销说明。
- **确定性测试（低）**：新增仅测试目标启用的`TELEMETRY_CSV_TEST_HOOKS`事件钩子，在真实write/flush/close前注入位错误或异常，并用条件变量把写线程停在第一次取队列前。容量1突发现在精确断言5次提交为`written=1,dropped=4`、文件为表头加1行；不再把调度导致的`dropped>0`当必然。另覆盖栈数组/指针接口、空指针和错误计数、容量0、`disable()`后拒绝、写到第2行失败、首次flush失败、最终close失败、写线程异常；所有失败用例断言守恒且不误报成功。

本机在批准后的改动上实测（Windows，g++ 15.2.0；测试目标需`-DTELEMETRY_CSV_TEST_HOOKS=1`，生产记录器另以不带宏的O2编译通过）：

```text
g++ -std=c++17 -Wall -Wextra -Werror -O2 -g -pthread -DTELEMETRY_CSV_TEST_HOOKS=1 -I. tests/telemetry_csv_test.cpp tools/telemetry_csv.cpp -o /tmp/telemetry_csv_test && /tmp/telemetry_csv_test
write failure: written=0 dropped=3 calls=2
flush failure: written=0 dropped=4
close failure: written=0 dropped=4 calls=1
writer exception: written=0 dropped=4 calls=2
telemetry_csv_test passed

g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -D_GLIBCXX_DEBUG -D_GLIBCXX_ASSERTIONS -pthread -DTELEMETRY_CSV_TEST_HOOKS=1 -I. tests/telemetry_csv_test.cpp tools/telemetry_csv.cpp -o /tmp/telemetry_csv_test_dbg && /tmp/telemetry_csv_test_dbg
write failure: written=0 dropped=3 calls=2
flush failure: written=0 dropped=4
close failure: written=0 dropped=4 calls=1
writer exception: written=0 dropped=4 calls=2
telemetry_csv_test passed
```

O2版本又连续重复5次，5次退出码均为0，四项故障统计逐次一致且均输出`passed`；调试迭代器版本退出码0。close失败用例允许“本批此前已周期flush提交”或“仍为尾批而全部转入dropped”两种合法时序，只断言失败被置位且`written+dropped==4`；本机共7次实测（首次O2、调试版、O2五次重复）均为后者。`git diff --check`通过。

**未验证边界**：再次尝试`ping` Jetson `192.168.123.50`超时，SSH 22端口`Connection timed out`，因此仍未能整机编译/链接或跑CTest，也没有真实CSV重导入。Windows本机g++探测整机入口停在缺少`fmt/core.h`等第三方依赖，未完成入口编译；静态核对三处`put`构造：NO FRAME为36个固定字段+11项EKF循环、正常控制为32个固定字段+4项目标标识分支+11项EKF、相机为17个固定字段，顺序与表头一致。该静态核对不等同于整机编译，真实运行仍需按7.3的安全前提验证。

### 7.5 Jetson真机部署与ARM64编译验证（2026-12-28）

- **部署范围**：通过NoMachine保存的连接元数据重新确认目标为`192.168.123.50`后，SSH恢复可达。用`git archive HEAD`从干净提交`071fbee`生成本地归档（SHA-256 `07b5840678887be57dd53a7c3d37d67ffd68b33db13d8930c074357295faf482`），传到Jetson并核对成功，解包至全新目录`~/vision-telemetry-071fbee/src`。未改动原有`~/sp_vision_25`或此前验证目录。Windows归档时间领先Jetson时钟，解包时tar提示时间戳在未来；构建完成后仅将新部署树源码mtime归一化并重新增量构建确认稳定，未改内容。
- **目标环境与构建**：Jetson为`5.15.199-tegra`、6核、g++ 11.4.0、OpenCV 4.8.0、ROS Humble。非登录环境执行Release CMake配置成功；首轮构建较长，日志中的未来时间警告来自上述时钟差错位。加载`/opt/ros/humble/setup.bash`后重新配置并构建`autoaim_ros2_node`成功；此前非登录配置对部分ROS2可选代码提示not found，根目录的ROS节点目标在加载环境后实际编译链接成功。随后再次增量构建显示`auto_aim_debug_mpc`和`telemetry_csv_test`均为已构建、无需重编。
- **产物**（位于Jetson `~/vision-telemetry-071fbee/src/build`）：
  - `auto_aim_debug_mpc`：2,108,136字节，SHA-256 `4e5716a846fac3a87fa9be272c3ee0592fe6f00a6cc710e1854b8e6bab537dae`。
  - `telemetry_csv_test`：89,344字节，SHA-256 `0b01af976b988604c517acd03cfe93a3f2ca95f525d196aa558502ce563c874f`。
  - `autoaim_ros2_node`：3,133,488字节，SHA-256 `50c73b17999e52471d8927038569ec73b9cf118a0522f717b881f5d08c038aa0`。
- **真机测试**：CTest最终`8/8通过，0失败，总耗时1.66 s`（`~/vision-telemetry-071fbee/ctest_final.log`），包含新增`telemetry_csv_test`及既有7项测试。直接运行ARM64版`telemetry_csv_test`退出0：`write failure written=0 dropped=3`、`flush failure written=0 dropped=4`、`close failure written=0 dropped=4`、`writer exception written=0 dropped=4`，最后输出`telemetry_csv_test passed`。至此`auto_aim_debug_mpc`整机入口在真机实际编译链接通过，不再只是静态核对；此前Windows主机缺依赖未编译的限制由本结果补上。
- **动态库核验**：Jetson上`ldd auto_aim_debug_mpc`未出现`not found`，`libMvCameraControl.so`解析到新部署树的`io/hikrobot/lib/arm64/libMvCameraControl.so`；`readelf -d`的RUNPATH依次包含部署树Hikrobot/MindVision ARM64库及OpenVINO路径。加载ROS环境后`ldd autoaim_ros2_node`缺失库计数为0。
- **验证边界**：部署是独立目录中的真机原生构建与测试，**没有安装覆盖现有生产仓库，也没有启动**`auto_aim_debug_mpc`、`autoaim_ros2_node`、`camera_test`或任何串口/云台/摩擦轮/开火程序。因此CTest与直接记录器测试均是硬件无关验证；仍无真机运行产生的CSV、带负载帧率/帧龄、PlotJuggler实机导入、实际落盘故障注入或发射结论。整机真实运行仍需按7.3的安全前提由有权限人员在确认不会发射的条件下进行。
