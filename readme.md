# KAIWU 哨兵视觉

`fix/sentry-tracking-prediction` · 基于同济 SuperPower 战队 2025 赛季视觉工程

**[RM 2027 新装甲板回放](sim/armor27/README.md)**　·　[同帧对照实测](sim/armor27/ADAPTIVE.md)　·　[哨兵模块与参数](docs/sentry_autoaim_modules_and_parameters.md)　·　[同济原版说明](docs/sp_vision_25.md)

## 从哪里开始

| 想做的事 | 入口 | 需要的环境 |
| --- | --- | --- |
| 用自己的录像检查红蓝编号、四角和双板显示 | [离线回放指南](sim/armor27/README.md) | Python、OpenCV、OpenVINO 和模型文件 |
| 比较新旧方法、排查长视频卡顿 | [第二轮对照](sim/armor27/ADAPTIVE.md) · [首轮记录](sim/armor27/RESULTS.md) | 同一份无框视频，比较相同采样帧 |
| 区分 Python 回放、ROS 2 仿真和实机桥接 | [仿真目录说明](sim/README.md) | 各入口独立，依赖不同 |
| 阅读哨兵 C++ 实现 | [模块说明](docs/sentry_autoaim_modules_and_parameters.md) · [应用入口](src/README.md) · [配置](configs/) | 根目录 [CMake 工程](CMakeLists.txt) |
| 查找相机标定工具、测试与项目依赖 | [标定工具](calibration/) · [测试目录](tests/) · [原版环境说明](docs/sp_vision_25.md) | 部分程序依赖设备或 ROS 2 |

### 在本地回放一段视频

首次使用先按 [模型与环境准备](sim/armor27/README.md) 安装依赖并准备模型。以下命令从仓库根目录执行。把一段未画框的录像放到 `sim/armor27/clips/input.mp4`。

```shell
cd sim/armor27
python measure.py clips/input.mp4 --model adaptive --team all
python render.py clips/input.mp4 results/input_adaptive.json results/input.mp4
```

打开 `results/input.mp4` 查看回放，逐帧坐标保存在 `results/input_adaptive.json`。只看蓝方或红方时可将 `--team all` 改为 `--team B` 或 `--team R`。已画框的视频会干扰颜色判断。

这个流程只读本地录像，无需编译根工程或连接相机、串口。Python 模块不会自动替换 C++ 运行时的检测器。

## 目录速查

| 目录 | 存放内容 |
| --- | --- |
| [src](src/) · [tasks](tasks/) | 应用入口和算法实现。按任务分为 [装甲板视觉](tasks/auto_aim/)、[能量机关](tasks/auto_buff/) 和 [全向感知](tasks/omniperception/) |
| [io](io/) · [ros2](ros2/) | 相机与通信接口、ROS 2 消息适配和独立桥接节点 |
| [configs](configs/) · [calibration](calibration/) | 设备、场景、[PlotJuggler 布局](configs/plotjuggler/)及标定工具源码 |
| [assets](assets/) | C++ 工程的模型、样例和其他资源。Python 回放使用单独的本地模型目录 |
| [sim](sim/) | ROS 2 融合仿真和 [RM 2027 离线模块](sim/armor27/) |
| [tests](tests/) · [tools](tools/) | C++ 测试程序与通用工具 |
| [docs](docs/) | 哨兵分支协作资料与上游历史说明 |

## 从旧版更新

13 个应用和 23 个测试程序已按用途归档。CMake 目标、可执行文件位置、配置路径和 Python 回放命令保持不变。已有构建目录可用 `cmake -S . -B build` 刷新。直接引用旧 `.cpp` 路径的脚本可查 [应用路径表](src/README.md) 和 [测试路径表](tests/README.md)。

原先放在根目录的 PlotJuggler 布局已移到 [configs/plotjuggler/](configs/plotjuggler/)。如果本机保存过旧路径，重新选择 [buff_layout.xml](configs/plotjuggler/buff_layout.xml) 或 [mpc_layout.xml](configs/plotjuggler/mpc_layout.xml)。

## 测试与构建

- **离线回放**　在仓库根目录运行 `python -m unittest discover -s sim/armor27 -v`，或进入 `sim/armor27` 执行 `python -m unittest -v`。未准备权重时，依赖模型的用例会跳过。
- **C++ 工程**　依赖和目标以 [CMakeLists.txt](CMakeLists.txt) 为准。配置阶段会根据 ROS 2 依赖决定是否生成相应目标。在已配置的构建目录中用 `ctest -N` 列出已注册的测试。其他独立程序见 [测试索引](tests/README.md)。
- **融合仿真**　[sim/CMakeLists.txt](sim/CMakeLists.txt) 是独立工程。外部依赖和入口见 [仿真说明](sim/README.md)。

## 来源与许可

保留[同济 SuperPower 原始工程说明、作者及参考文献](docs/sp_vision_25.md)和 [MIT 许可证](LICENSE)。第三方 SDK、模型及赛事素材的使用条件以各自来源为准。
