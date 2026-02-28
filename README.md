# DeepSORT + YOLOv8 火焰/烟雾目标追踪项目

## 项目简介

本项目实现了一个基于 **DeepSORT** 和 **YOLOv8** 的多目标追踪系统，专门用于火焰和烟雾的检测与追踪。

### 核心功能

- 🔥 **火焰检测与追踪** - 实时识别并追踪视频中的火焰
- 💨 **烟雾检测与追踪** - 实时识别并追踪视频中的烟雾
- 🎯 **多目标追踪** - 为每个目标分配唯一ID，跨帧保持身份
- 📊 **实时统计** - 显示当前帧目标数、总追踪数、类别统计

### 技术架构

```
视频输入 → YOLOv8检测 → 外观特征提取 → 卡尔曼滤波预测 → 级联匹配 → 带ID的追踪结果
                ↓
         DeepSORT追踪器
         ├─ 检测框 (bbox)
         ├─ 外观特征 (OSNet)
         ├─ 运动预测 (Kalman Filter)
         └─ 数据关联 (Cascade Matching)
```

## 项目结构

```
deepsort_tracking_demo/
├── track.py                 # 主程序入口
├── models/
│   ├── best.pt              # YOLOv8 火焰/烟雾检测权重
│   └── WEIGHTS_NOTE.md      # 权重文件说明
├── input_video.mp4          # 输入视频文件
├── output/
│   └── tracked_video.mp4    # 追踪结果输出
├── requirements.txt         # Python依赖包
├── README.md                # 本文件
└── DEEPSORT_EXPLAINED.md    # DeepSORT算法详解
```

## 环境要求

- Python >= 3.8
- OpenCV >= 4.8
- PyTorch >= 2.0 (YOLOv8依赖)
- CUDA (可选，用于GPU加速)

## 安装步骤

### 1. 解压项目

```bash
tar -xzvf deepsort_tracking_demo.tar.gz
cd deepsort_tracking_demo
```

### 2. 创建虚拟环境（推荐）

```bash
# 使用venv
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 或使用conda
conda create -n tracking python=3.10
conda activate tracking
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

**requirements.txt 内容：**
```
ultralytics>=8.0.0
deep-sort-realtime>=1.3.2
opencv-python>=4.8.0
numpy>=1.24.0
torch>=2.0.0
torchvision>=0.15.0
```

### 4. 验证安装

```bash
python -c "from ultralytics import YOLO; from deep_sort_realtime.deepsort_tracker import DeepSort; print('✓ 依赖安装成功')"
```

## 使用方法

### 基本用法

```bash
python track.py --source input_video.mp4 --output output/result.mp4
```

### 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--weights` | `models/best.pt` | YOLOv8权重文件路径 |
| `--source` | `input_video.mp4` | 输入视频路径 |
| `--output` | `output/tracked_video.mp4` | 输出视频路径 |
| `--conf` | `0.3` | 检测置信度阈值 |
| `--no-deepsort` | `False` | 禁用DeepSORT，使用简化IOU追踪 |

### 使用示例

```bash
# 示例1: 使用默认参数
python track.py

# 示例2: 指定输入输出
python track.py --source my_video.mp4 --output results/output.mp4

# 示例3: 提高置信度阈值（减少误检）
python track.py --conf 0.5

# 示例4: 使用简化追踪器（无需安装deep-sort-realtime）
python track.py --no-deepsort

# 示例5: 使用自定义权重
python track.py --weights my_custom_model.pt
```

## 输出说明

### 视频画面元素

```
┌─────────────────────────────────────┐
│  [Frame: 150]                       │  ← 当前帧号
│  [Active: 3]                        │  ← 当前活跃目标数
│  [Total: 12]                        │  ← 历史总追踪目标数
│  [Smoke: 1 | Fire: 2]              │  ← 类别统计
├─────────────────────────────────────┤
│                                     │
│   ┌────────┐                        │
│   │ fire   │  ← 红色框 = 火焰       │
│   │ ID:5   │  ← 追踪ID              │
│   └────────┘                        │
│                                     │
│        ┌──────────┐                │
│        │ smoke    │  ← 灰色框 = 烟雾│
│        │ ID:8     │                │
│        └──────────┘                │
│                                     │
└─────────────────────────────────────┘
```

### 类别颜色

| 类别 | ID | 颜色 | 说明 |
|------|-----|------|------|
| smoke | 0 | 灰色 (128,128,128) | 烟雾 |
| fire | 1 | 红色 (0,0,255) | 火焰 |
| box | 2 | 绿色 (0,255,0) | 盒子/边界框 |

## 模型信息

### YOLOv8 检测模型 (`best.pt`)

- **框架**: Ultralytics YOLOv8
- **版本**: 8.3.247
- **训练日期**: 2026-01-09
- **检测类别**: smoke (烟雾), fire (火焰), box (盒子)
- **模型大小**: ~6.2 MB
- **输入尺寸**: 640x640 (自动调整)

### DeepSORT 追踪器参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `max_age` | 30 | 轨迹最大存活帧数 |
| `n_init` | 3 | 确认轨迹所需连续检测次数 |
| `max_iou_distance` | 0.7 | IOU匹配阈值 |
| `max_cosine_distance` | 0.2 | 外观特征匹配阈值 |
| `nn_budget` | 100 | 外观特征库预算 |

## 运行模式

### 模式1: 完整模式（推荐）

需要安装所有依赖：`ultralytics`, `deep-sort-realtime`, `torch`

- YOLOv8 进行目标检测
- DeepSORT 进行多目标追踪
- 外观特征 + 运动特征联合匹配
- 最佳追踪效果

### 模式2: 简化模式

仅需安装：`opencv-python`, `numpy`

- 模拟检测或简化检测
- IOU-based 简化追踪器
- 无需PyTorch，运行更快
- 适合快速测试

切换方式：
```bash
# 简化模式
python track.py --no-deepsort
```

## 故障排除

### 问题1: `ModuleNotFoundError: No module named 'ultralytics'`

**解决**：
```bash
pip install ultralytics
```

### 问题2: `ModuleNotFoundError: No module named 'torch'`

**解决**：
```bash
# CPU版本
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU版本 (CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 问题3: 视频无法打开

**检查**：
```bash
# 确认视频文件存在
ls -la input_video.mp4

# 确认OpenCV支持该格式
python -c "import cv2; print(cv2.getBuildInformation()) | grep -i ffmpeg"
```

### 问题4: 检测不到目标

**解决**：
- 降低置信度阈值：`--conf 0.1`
- 检查权重文件是否正确加载
- 确认视频内容包含火焰/烟雾

### 问题5: 追踪ID频繁切换

**解决**：
- 调整DeepSORT参数：`max_age`, `n_init`
- 提高检测置信度：`--conf 0.5`
- 确保视频帧率稳定

## 性能优化

### GPU加速

```bash
# 检查CUDA可用
python -c "import torch; print(torch.cuda.is_available())"

# YOLOv8自动使用GPU（如果可用）
python track.py --source input.mp4
```

### 降低分辨率

修改 `track.py` 中的检测分辨率：
```python
results = self.detector(frame, imgsz=320, verbose=False)  # 默认640
```

### 跳帧处理

```python
# 只处理每第N帧
if self.frame_count % 2 == 0:  # 每2帧处理一次
    detections = self.detect(frame)
```

## 扩展开发

### 添加新类别

1. 训练新的YOLOv8模型
2. 更新 `class_names` 和 `class_colors`：
```python
self.class_names = {0: 'smoke', 1: 'fire', 2: 'new_class'}
self.class_colors = {0: (128,128,128), 1: (0,0,255), 2: (0,255,0)}
```

### 自定义追踪逻辑

修改 `SimpleTracker` 类或调整 `DeepSort` 参数：
```python
self.tracker = DeepSort(
    max_age=60,        # 增加存活时间
    n_init=5,          # 增加确认阈值
    max_iou_distance=0.5,  # 更严格的IOU匹配
)
```

### 导出追踪数据

在 `process()` 方法中添加：
```python
# 保存追踪轨迹到文件
with open('tracks.txt', 'a') as f:
    for track in tracks:
        f.write(f"{self.frame_count},{track['id']},{track['bbox']}\n")
```

## 参考资料

- [YOLOv8官方文档](https://docs.ultralytics.com/)
- [DeepSORT论文](https://arxiv.org/abs/1703.07402)
- [deep-sort-realtime库](https://github.com/levan92/deep_sort_realtime)

## 许可证

本项目仅供学习和研究使用。YOLOv8权重文件遵循 AGPL-3.0 许可证。

## 联系方式

如有问题或建议，欢迎反馈。

---

**最后更新**: 2026-02-28
