# 仿真与离线回放

[分支首页](../readme.md) · [装甲板回放指南](armor27/README.md) · [性能与抽查记录](armor27/ADAPTIVE.md)

## 选择入口

| 手头的输入 | 对应目录或文件 | 产物 |
| --- | --- | --- |
| 本地无框录像、官方片段 | [armor27/](armor27/) | 装甲板编号、四角坐标、标注视频和网页索引 |
| 需要对比两版检测结果的同一段录像 | [audit.py](armor27/audit.py) · [compare_video.py](armor27/compare_video.py) | 两份按源帧编号对齐的 JSON 和同帧对照视频 |
| ROS 2 决策、导航模拟环境和地图 | [fusion_sim.py](fusion_sim.py) · [autoaim_sim_node.cpp](autoaim_sim_node.cpp) | 融合仿真的节点状态与运行记录 |

## Python 视频回放

在 [armor27/](armor27/) 目录中按 [README](armor27/README.md) 准备模型。该模块可独立运行，无需 ROS 2。回放使用视频文件，不打开相机或串口。

| 本地目录 | 存放内容 |
| --- | --- |
| `armor27/checkouts/` | 获取模型与校准样本用的上游副本 |
| `armor27/models/` | 校验通过的 OpenVINO 文件及校准样本 |
| `armor27/clips/` | 自己的无框录像或下载的官方片段 |
| `armor27/results/` | 测量 JSON、对照视频、统计表和生成的网页 |

这四个目录由本地流程使用，Git 默认忽略。网页只会列出 [gallery.py](armor27/gallery.py) 登记且已生成的示例。自定义文件名的回放可以直接打开导出的 MP4。

## ROS 2 融合仿真

- [CMakeLists.txt](CMakeLists.txt) 在此目录独立定义 `autoaim_sim_node`，引用上层 C++ 工程中的源码。根目录构建不会自动生成这个节点。
- [fusion_sim.py](fusion_sim.py) 依赖 ROS 2 Python 环境、外部决策工程的 `sim_decision_closed_loop` 和 `mock_nav2_sim` 模块，以及地图、路点和已构建的节点。脚本中的绝对路径来自原开发环境。
- [ros2/autoaim_ros2_node.cpp](../ros2/autoaim_ros2_node.cpp) 是根工程的相机桥接节点，可按依赖条件编译。使用本地录像时只需进入 [armor27/](armor27/)。
