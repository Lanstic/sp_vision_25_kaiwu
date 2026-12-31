# 测试目录

[分支首页](../readme.md) · [CMake 目标定义](targets.cmake) · [RM 2027 离线测试](../sim/armor27/README.md)

原来的 `tests/<程序名>.cpp` 已按用途分组。目标名、构建目录中的可执行文件位置和 CTest 名称保持不变。文件名带 `test` 的程序可能访问相机、串口或其他设备。仅检查已注册的测试时，在完成配置的构建目录中运行 `ctest -N`，该命令只列出用例。

## CTest 注册项

| 目标 | 源文件 | 覆盖范围 |
| --- | --- | --- |
| `gimbal_protocol_test` | [gimbal_protocol_test.cpp](unit/gimbal_protocol_test.cpp) | 协议数据校验 |
| `searcher_test` | [searcher_test.cpp](unit/searcher_test.cpp) | 搜索模块的单元测试 |

## 其他独立程序

以下按代码用途分类。具体依赖、输入和设备访问以程序源码为准。

| 分类 | 源文件 |
| --- | --- |
| 录像与算法 | [auto_aim_test](offline/auto_aim_test.cpp) · [auto_buff_test](offline/auto_buff_test.cpp) · [detector_video_test](offline/detector_video_test.cpp) · [planner_test_offline](offline/planner_test_offline.cpp) |
| 工业相机与标定 | [camera_test](camera/camera_test.cpp) · [camera_thread_test](camera/camera_thread_test.cpp) · [camera_detect_test](camera/camera_detect_test.cpp) · [handeye_test](camera/handeye_test.cpp) |
| USB 相机 | [usbcamera_test](camera/usbcamera_test.cpp) · [usbcamera_detect_test](camera/usbcamera_detect_test.cpp) · [multi_usbcamera_test](camera/multi_usbcamera_test.cpp) |
| 通信与设备 | [cboard_test](hardware/cboard_test.cpp) · [dm_test](hardware/dm_test.cpp) · [gimbal_test](hardware/gimbal_test.cpp) · [gimbal_response_test](hardware/gimbal_response_test.cpp) · [fire_test](hardware/fire_test.cpp) |
| 模块联调 | [minimum_vision_system](integration/minimum_vision_system.cpp) · [planner_test](integration/planner_test.cpp) |
| ROS 2 消息 | [publish_test](ros2/publish_test.cpp) · [subscribe_test](ros2/subscribe_test.cpp) · [topic_loop_test](ros2/topic_loop_test.cpp) |

## Python 回归测试

先按 [模型准备说明](../sim/armor27/README.md) 配好环境。仓库根目录和 `sim/armor27` 目录分别使用以下命令，任选一种。

| 当前目录 | 命令 |
| --- | --- |
| 仓库根目录 | `python -m unittest discover -s sim/armor27 -v` |
| `sim/armor27` | `python -m unittest -v` |

[基础回放测试](../sim/armor27/test_replay.py)和[自适应区域、双窗与日志测试](../sim/armor27/test_adaptive.py)保留原脚本路径。进入 `sim/armor27` 后也可以运行 `python -m unittest test_replay test_adaptive`。未准备模型时，注意测试输出中的 `skipped` 数量。
