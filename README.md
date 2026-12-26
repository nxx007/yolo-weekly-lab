# YOLO 目标检测课程实验

本项目为 YOLO 目标检测系列实验的代码整理，按周组织，涵盖 PyTorch 基础、自定义数据集与画框验证、YOLO 推理与视频检测、以及 GPU 性能基线测试。

## 环境要求

- Python 3.x（Windows 侧 `E:\Python\python.exe`）
- PyTorch `2.11.0+cu128`（CUDA 12.8）
- Ultralytics `8.4.247`
- OpenCV（opencv-python）
- GPU：NVIDIA GeForce RTX 5060 Laptop GPU（8151 MiB，驱动 621.01）

安装依赖：

```powershell
E:\Python\python.exe -m pip install ultralytics opencv-python
E:\Python\python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

## 目录结构

```
.
├── README.md
├── .gitignore
├── week1\              # PyTorch 基础：张量、自动微分、Dataset/DataLoader、CNN、MNIST
│   └── 05_MNIST_CNN.py
├── week2\              # 自定义 YOLO 数据集与画框验证
│   ├── MyDataset.py
│   └── 画框脚本.py
└── week3\              # YOLO 推理、摄像头视频检测、指定帧信息
    ├── predict.py
    ├── make_video.py
    └── print_frame_info.py
```

## 运行方式

在仓库根目录执行（需先准备好权重与数据集，见下节）：

```powershell
# 第一周：MNIST CNN 训练
E:\Python\python.exe week1\05_MNIST_CNN.py

# 第二周：自定义 Dataset 与画框验证
E:\Python\python.exe week2\MyDataset.py
E:\Python\python.exe week2\画框脚本.py

# 第三周：官方 API 单图推理 / 摄像头实时检测 / 指定帧坐标置信度
E:\Python\python.exe week3\predict.py
E:\Python\python.exe week3\make_video.py
E:\Python\python.exe week3\print_frame_info.py
```

## 性能基线结果（FP32，RTX 5060 Laptop GPU）

对 coco128 数据集（128 张图）逐张推理，统计单张平均推理耗时与显存占用：

| 输入尺寸 | 平均推理时间 (ms) | 平均 FPS (纯推理) | 显存占用（任务管理器） |
|---|---|---|---|
| 640  | 13.05 | 76.28 | 约 1.9 GB |
| 1280 | 12.48 | 80.15 | 约 2.1 GB |

说明：yolov8n 为轻量模型，在本机 GPU 上未饱和，640 与 1280 两档纯推理速度差异不显著，但显存随输入尺寸增大而上升。以上为 FP32 推理耗时（`r.speed['inference']`），不含读图与后处理。

## 权重与数据集获取

- 模型权重 `yolov8n.pt`：由 Ultralytics 官方提供，可运行 `yolo` 或到官方 releases 下载后放在脚本同级目录；体积约 6.25 MB，按 `.gitignore` 不入库。
- 数据集：coco128（128 张图及标签），从 Ultralytics 官方获取；第二周画框脚本依赖 `data/my_text/` 下的图片、标签与 `classes.txt`。
- 视频 `detect_video.mp4`、检测结果图与 `runs/` 输出均不入库。

## 成员与贡献

本项目由课程小组协作完成，各成员按周分工整理代码并通过 Pull Request 提交，具体贡献见提交记录（commit history）与 PR 记录。
