# C++ 应用入口

[分支首页](../readme.md) · [应用目标定义](targets.cmake) · [哨兵模块与参数](../docs/sentry_autoaim_modules_and_parameters.md) · [测试索引](../tests/README.md)

下表中的目标名也是源文件名去掉 `.cpp` 后的名称。旧版 `src/<目标名>.cpp` 已按用途分组。原来用 CMake 构建或直接运行编译产物的脚本可以继续使用。

| 子目录 | 用途 | 构建目标和源码 |
| --- | --- | --- |
| [sentry/](sentry/) | 哨兵，按 ROS 2 依赖启用 | [sentry](sentry/sentry.cpp) · [sentry_bp](sentry/sentry_bp.cpp) · [sentry_debug](sentry/sentry_debug.cpp) · [sentry_multithread](sentry/sentry_multithread.cpp) |
| [standard/](standard/) | 标准车 | [standard](standard/standard.cpp) · [mt_standard](standard/mt_standard.cpp) · [standard_mpc](standard/standard_mpc.cpp) |
| [debug/](debug/) | 装甲板与能量机关调试 | [auto_aim_debug_mpc](debug/auto_aim_debug_mpc.cpp) · [mt_auto_aim_debug](debug/mt_auto_aim_debug.cpp) · [auto_buff_debug](debug/auto_buff_debug.cpp) · [auto_buff_debug_mpc](debug/auto_buff_debug_mpc.cpp) |
| [uav/](uav/) | 空中机器人 | [uav](uav/uav.cpp) · [uav_debug](uav/uav_debug.cpp) |

## 构建兼容性

- [根工程](../CMakeLists.txt) 通过 `include` 加载 [targets.cmake](targets.cmake)，所有应用仍在同一层定义。使用原来的单配置构建目录时，产物保持在 `build/<目标名>`。
- 源文件路径有变动。拉取后可在仓库根目录运行 `cmake -S . -B build` 重新生成构建文件。自行维护的 IDE 任务或编译脚本如果直接指定旧 `.cpp` 文件，请按上表修改。
- 四个哨兵目标需要 `ament_cmake`、`rclcpp`、`std_msgs`、`rosidl_typesupport_cpp` 和 `sp_msgs`。独立的 [相机桥接节点](../ros2/autoaim_ros2_node.cpp) 使用原有的 `sensor_msgs` 条件单独判断。
- 算法和头文件仍在 [tasks/](../tasks/)，硬件接口仍在 [io/](../io/)，运行配置仍在 [configs/](../configs/)。[仿真与离线回放](../sim/README.md) 有独立入口。
