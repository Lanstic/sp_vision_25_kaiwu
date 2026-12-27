# 报告遗留问题修复：改动与验证记录

基线：`fix/multi-target-fallback`，起点提交 `4dd933b`。本记录只陈述本机实际执行的验证；没有执行的编译、CTest 和实车项目明确标为未验证。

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

## 3. 未验证（不能写成通过）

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

## 5. 本机验证结论

已实际通过：队列最新帧与清空语义、时效边界和非法阈值处理（调试断言+Werror+O1）。

未验证：工程级编译/链接、CTest中其余目标、ROS 2桥接、UI叠加、真实相机/SDK恢复、真实IMU与下位机、实车性能与安全。报告结论仍只能是“修复已写入本地源码，待目标机编译和实车回归”，不能写成“实机改善已生效”。