# RM 2027 新装甲板离线回放

用本地无框录像检查红蓝编号、四角坐标和双板显示。运行时不需要相机、串口或 ROS 2。所有命令均在本目录执行。

[第二轮实测与复现](ADAPTIVE.md) · [首轮评测](RESULTS.md)

| 任务 | 入口 | 输出 |
| --- | --- | --- |
| 首次准备 | [prepare.py](prepare.py) · [official.py](official.py) | 本地模型、校准样本、可选的官方片段 |
| 检查自己的录像 | [measure.py](measure.py) · [render.py](render.py) | 逐帧 JSON 和带双窗的 MP4 |
| 比较同一帧的两种检测方法 | [audit.py](audit.py) · [compare_video.py](compare_video.py) · [spotcheck.py](spotcheck.py) | 同帧视频、时延统计和位置抽查 |
| 查看演示或排查卡顿 | [gallery.py](gallery.py) · [soak.py](soak.py) | 回放页或分段性能记录 |
| 回归测试 | [test_replay.py](test_replay.py) · [test_adaptive.py](test_adaptive.py) · [bench.py](bench.py) · [compare.py](compare.py) | 单元测试、模型对照和一致性记录 |
| 红蓝交替仿真 | [simulate.py](simulate.py) · [vote.py](vote.py) · [sim_video.py](sim_video.py) | 仿真记录和可视化视频 |

## 首次准备

Windows 使用 Python 3.14，以下命令在本目录执行。需要 Git、可访问上游公开仓库的网络环境和中文字体。每份上游模型保留其原有权利归属，本仓库不分发权重。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
git clone --no-checkout https://github.com/SIT-OneToThree/sp_vision_25_kaiwu.git checkouts/side
git -C checkouts/side switch --detach 08cc437cf8318f8cbcb8e3d89e08d2a0213720ed
git clone --no-checkout https://github.com/PaiJiang153/rm2027-armor-yolo-pose.git checkouts/infantry
git -C checkouts/infantry switch --detach df51121f74f6369cdb3aa77fee3522e6a756a217
python prepare.py checkouts
python -m unittest -v
```

模型使用 OpenVINO IR。prepare.py 核验两个仓库的版本和 14 个模型文件的 SHA-256，XML 按 LF 统一换行。旧版模型由 git show 从哨兵旧版本读取。无需运行上游脚本或加载 pickle。

## 用自己的录像

把录像放到 `clips/input.mp4`。原片分辨率为 16∶9 时可以先试 `adaptive`。窄画面或竖屏优先试 `side`。省略 `--model` 时默认使用 `side`。

```powershell
python measure.py clips/input.mp4 --model adaptive --team all
python render.py clips/input.mp4 results/input_adaptive.json results/input.mp4
```

播放器可直接打开 `results/input.mp4`。改用其他模式时，第二条命令中的 JSON 文件名也要换成相应的 `input_模式名.json`。加 `--area-order` 可比较原来的面积排序。双窗的顺序和缩放只影响展示。

## 官方片段同帧对照

完成模型准备后，运行以下命令生成同帧对照、稳定双窗和网页索引。打开 results/index.html，按“下一处差异”检查两种算法输出数量不同的帧。

```powershell
python official.py clips 70
python audit.py clips/clip70.mp4 --label B7 --dest results
python spotcheck.py results/clip70_wide.json results/clip70_adaptive.json
python compare_video.py clips/clip70.mp4 results/clip70_wide.json results/clip70_adaptive.json results/compare_B7.mp4
python render.py clips/clip70.mp4 results/clip70_adaptive.json results/stable_B7.mp4
python gallery.py
```

以下命令可给同一个网页增加整帧回放。已运行上面的 `audit.py` 时可直接跳到 `render.py`。

```powershell
python official.py clips 70
python measure.py clips/clip70.mp4 --model wide --label B7
python render.py clips/clip70.mp4 results/clip70_wide.json results/B7_3m.mp4 --title "蓝方 7 号    /    3 m 平视旋转"
python gallery.py
```

official.py 只取所选视频的 ZIP64 区段并校验 CRC。去掉片段编号可列目录。gallery.py 按 videos 列表中的文件名收录已完成的演示，核对总帧数及首、中、尾画面。

## 长录像与参数

```powershell
python soak.py clips/input.mp4 --model adaptive --window 450
```

- `soak.py` 按窗口记录时延和内存。measure.py 和 soak.py 默认用两个解码线程，`--decode-threads 0` 恢复自动线程数。长录像优先用 measure.py。audit.py、渲染器和性能报告汇总阶段会把测量记录读入内存。
- `measure.py --team all|B|R` 过滤识别输出。网页红蓝按钮按片段筛选。`--label B7` 只在推理结束后计数，不能用来限制预测类别。
- 默认按源帧率取最接近 30 fps 的整数步长。`--fps 120` 可对不超过 120 fps 的输入逐帧处理。导出播放速率和推理速度是两项独立指标。
- 对有固定画中画的输入可加 `--ignore-pip` 屏蔽右上角宽 34%、高 57% 的区域。它不会消除主画面的烧录线条。正式评测请用干净原片。
- 输出角点相对于原片，依次左上、左下、右下、右上。函数 tongji_order 转成同济 2025 Armor.points 的左上、右上、右下、左下。未假定新装甲板的实际尺寸。
- 原始检测按帧独立输出。执行 `python vote.py results/input_adaptive.json` 可单独生成编号投票版本。只有同色框连续两帧编号一致、与当前帧对应唯一且外接框 IoU 至少 0.4 时才改变当前编号。原编号保存在 raw_label，score 仍为原模型的分数。该选项可能使真实换号延后一帧，断帧立即清空，无历史补框。
- `side` 对应哨兵侧板权重。`wide` 在内存中将输入改为 640×384，并按步长 4 同步裁减坐标网格。16∶9 输入保留同样的有效像素。对更窄或竖屏素材优先用 side，wide 会缩小有效内容。

## 评测与仿真

```powershell
python bench.py
python compare.py
python official.py clips 11 70
python simulate.py clips --models wide
python vote.py results/simulation_wide.json
python sim_video.py clips
python gallery.py
```

bench.py 对旧模型、哨兵两版、步兵 n/s 两种精度和 wide 测原图、运动模糊、降亮度、JPEG 压缩和缩小还原。样图来自步兵仓库的校准集，文件名只说明预期编号。compare.py 交替运行 side 与 wide，时间包含预处理、推理与后处理，排除解码、模型编译和绘制。

simulate.py 取官方片段 70 和 11 首帧的两张手工标角贴图，施加可复现的平移、形变、模糊、变暗和红蓝分时消失。每帧每个编号最多一块，编号正确且四角平均欧氏误差不超过 8 像素计为匹配。单独统计缺席类别误报。误差是相对人工近似标角的图像像素误差，仅在 640×360 仿真坐标中成立。该场景无法验证真实测距、多车同号关联或控制效果。

## 版本和参考

- [大赛官方原片页面](https://bbs.robomaster.com/wiki/20204847/2320889?source=7)及[哨兵公开说明](https://github.com/SIT-OneToThree/sp_vision_25_kaiwu/blob/08cc437cf8318f8cbcb8e3d89e08d2a0213720ed/docs/armor_2027.md)用于定位新样式视频。下载器按固定版本的归档大小和索引校验内容。
- [旧哨兵基线](https://github.com/SIT-OneToThree/sp_vision_25_kaiwu/tree/b5abb64c3b97f896522ea1e1df0c9445ff8b5770)和[新侧板分支提交](https://github.com/SIT-OneToThree/sp_vision_25_kaiwu/tree/08cc437cf8318f8cbcb8e3d89e08d2a0213720ed)用于比较 22 列输出的模型。
- [步兵 YOLO11 Pose](https://github.com/PaiJiang153/rm2027-armor-yolo-pose/tree/df51121f74f6369cdb3aa77fee3522e6a756a217)提供四个对照模型、80 张校准图和角点约定。
- [同济 2025](https://github.com/TongjiSuperPower/sp_vision_25/tree/8392f7a16e3a9b261c656ad943a16cd495dfc9f4/tasks/auto_aim)用于核对四角次序和装甲板数据接口。[同济 2026 教程第五讲](https://github.com/TongjiSuperPower/sp_vision_tutorial_26/tree/2bb6179ef9900bd1e5e815c287994d7357e62fe4/lecture5)用于参考仿真真值和观测分离的结构。本项目只在图像平面做仿真，未移植三维 EKF 或实机控制链。
