# 基于 YOLOv8 与 ByteTrack 的视频目标检测与多目标跟踪系统

## 1. 项目简介
本项目面向本科课程设计，基于 `YOLOv8 + ByteTrack` 实现视频中的目标检测、多目标跟踪、稳定 ID 显示、轨迹绘制、区域计数与越线计数，并将结果保存为视频。

## 2. 已实现功能
- YOLOv8 视频目标检测
- ByteTrack 多目标跟踪
- 稳定 ID 显示
- 目标轨迹绘制（保留最近历史）
- 越线计数（同一 ID 去重）
- 区域计数（当前帧区域内人数）
- 处理结果视频保存

## 3. 推荐目录结构
```text
video_detection_project/
├─ input/                        # 输入视频
├─ output/                       # 输出视频
├─ docs/
│  └─ course_report_outline.md   # 课程报告详细目录
├─ requirements.txt              # Python 依赖
├─ yolo_video_detect.py          # 主程序（检测+跟踪+轨迹+计数）
├─ yolo_bytetrack_video.py       # 过程性测试脚本（可选保留）
├─ yolo_bytetrack_trail.py       # 过程性测试脚本（可选保留）
└─ yolo_bytetrack_count.py       # 过程性测试脚本（可选保留）
```

## 4. 环境要求
- Windows 10/11
- Python 3.10
- NVIDIA GPU（可选，推荐 RTX 系列）

## 5. 安装步骤
### 5.1 创建并激活虚拟环境
```powershell
cd d:\Code_work\video_detection_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 5.2 安装 PyTorch（GPU 版，CUDA 12.1）
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 5.3 安装项目依赖
```powershell
pip install -r requirements.txt
```

## 6. 运行示例
### 6.1 同时开启越线计数与区域计数
```powershell
python yolo_video_detect.py --source input/people-detection.mp4 --mode both --line "500,0;500,1080" --zone "300,200;900,200;900,800;300,800" --classes 0 --show
```

### 6.2 只做越线计数
```powershell
python yolo_video_detect.py --source input/people-detection.mp4 --mode line --line "500,0;500,1080" --classes 0 --show
```

### 6.3 只做区域计数
```powershell
python yolo_video_detect.py --source input/people-detection.mp4 --mode zone --zone "300,200;900,200;900,800;300,800" --classes 0 --show
```

## 7. 参数说明（主程序）
- `--source`：输入视频路径
- `--output`：输出视频路径
- `--model`：YOLO 模型，如 `yolov8n.pt`、`yolov8s.pt`
- `--classes`：类别过滤，`0` 表示 person，`-1` 表示全部类别
- `--min-track-frames`：最小稳定帧数阈值
- `--trail-len`：轨迹保留长度
- `--mode`：`line` / `zone` / `both`
- `--line`：计数线坐标，格式 `x1,y1;x2,y2`
- `--zone`：区域多边形坐标，格式 `x1,y1;x2,y2;...`

## 8. 输出结果说明
程序运行结束后终端会输出：
- 总处理帧数
- 原始唯一 ID 数量
- 稳定唯一 ID 数量
- 越线计数（line/both 模式）
- 区域人数（last/max，zone/both 模式）
- 输出视频保存路径

## 9. 常见问题
- `ModuleNotFoundError`：未激活 `.venv` 或依赖未安装。
- `Input video not found`：检查 `--source` 路径和文件名。
- `cuda available: False`：检查显卡驱动、PyTorch CUDA 版本安装。

## 10. 备注
`yolo_video_detect.py` 为最终主线脚本。其他 `yolo_bytetrack_*.py` 文件是阶段性测试脚本，可在答辩结束后按需归档或删除。
