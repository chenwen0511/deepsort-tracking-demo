# DeepSORT 详解

## 什么是 DeepSORT？

DeepSORT (Simple Online and Realtime Tracking with a Deep Association Metric) 是 2017 年提出的多目标追踪算法，是 SORT 算法的改进版本。

## 核心问题：为什么需要 DeepSORT？

**SORT 的问题**：
- 仅使用 IOU (交并比) 进行匹配
- 遮挡时容易丢失目标
- 身份切换 (ID Switch) 频繁

**DeepSORT 的改进**：
- 引入深度外观特征
- 级联匹配策略
- 更好的遮挡处理

## 算法架构

```
输入视频帧
    │
    ▼
┌─────────────┐
│  YOLOv8检测  │  ← 获取检测框 (x, y, w, h) + 置信度 + 类别
└─────────────┘
    │
    ▼
┌─────────────┐
│ 外观特征提取  │  ← 使用 OSNet 提取 128维特征向量
│  (OSNet)    │
└─────────────┘
    │
    ▼
┌─────────────┐
│  卡尔曼滤波  │  ← 预测目标在下一帧的位置
│  (Kalman)   │
└─────────────┘
    │
    ▼
┌─────────────┐
│  级联匹配   │  ← 外观特征 + 运动特征
│  (Cascade)  │
└─────────────┘
    │
    ▼
┌─────────────┐
│   IOU匹配   │  ← 仅使用运动特征（处理新出现目标）
└─────────────┘
    │
    ▼
输出带ID的追踪结果
```

## 核心组件详解

### 1. 外观特征提取器 (OSNet)

```python
# 输入: 检测框裁剪的图像 patch
# 输出: 128维特征向量 (归一化)
feature = extractor(crop)  # shape: (128,)
```

**作用**：即使目标被遮挡后重新出现，也能通过外观特征识别为同一目标。

### 2. 卡尔曼滤波器

**状态向量** (8维)：
```
[x, y, a, h, vx, vy, va, vh]
 │  │  │  │  │   │   │   └─ 高度变化率
 │  │  │  │  │   │   └────── 宽高比变化率
 │  │  │  │  │   └────────── Y方向速度
 │  │  │  │  └────────────── X方向速度
 │  │  │  └───────────────── 高度 (height)
 │  │  └──────────────────── 宽高比 (aspect ratio)
 │  └─────────────────────── Y坐标 (中心)
 └────────────────────────── X坐标 (中心)
```

**预测步骤**：
```
mean(t+1) = F * mean(t)     # F: 状态转移矩阵
cov(t+1) = F*cov(t)*F' + Q  # Q: 过程噪声
```

**更新步骤**：
```
K = cov*H' / (H*cov*H' + R)  # K: 卡尔曼增益
mean = mean + K * (z - H*mean)  # z: 观测值
cov = (I - K*H) * cov
```

### 3. 数据关联

#### 级联匹配 (Cascade Matching)

```python
# 代价矩阵 = 外观代价 + 运动代价
C = λ * C_motion + (1-λ) * C_appearance

# C_motion: 基于 IOU
C_motion = 1 - IOU(pred_bbox, det_bbox)

# C_appearance: 基于余弦距离
C_appearance = 1 - cosine_similarity(feature_i, feature_j)
```

**级联策略**：优先匹配最近出现过的目标，减少长时间遮挡后的错误匹配。

#### IOU 匹配

对级联匹配未成功的检测和轨迹，使用纯 IOU 匹配（处理新出现目标）。

### 4. 轨迹生命周期

```
检测 ──▶ 初始化轨迹 (Tentative) ──▶ 连续3帧确认 ──▶ Confirmed
                                          │
                                          ▼
                                    未匹配超过 max_age ──▶ Deleted
```

| 状态 | 说明 |
|------|------|
| Tentative | 试探状态，需要连续 n_init 帧确认 |
| Confirmed | 已确认，参与匹配 |
| Deleted | 已删除，不再追踪 |

## 代码中的关键参数

```python
DeepSort(
    max_age=30,           # 轨迹最大存活帧数（未匹配时）
    n_init=3,             # 确认轨迹所需连续检测次数
    max_iou_distance=0.7, # IOU匹配阈值（小于此值认为匹配）
    max_cosine_distance=0.2,  # 外观特征距离阈值
    nn_budget=100         # 外观特征库最大样本数
)
```

## 与 YOLOv8 的集成

```python
# 1. 检测
results = yolo(frame)
detections = [(bbox, conf, cls) for r in results]

# 2. 追踪
tracks = deepsort.update_tracks(detections, frame=frame)

# 3. 结果
for track in tracks:
    track_id = track.track_id      # 唯一ID
    bbox = track.to_ltrb()         # 边界框
    class_id = track.det_class     # 类别
```

## 应用场景

- **智能监控**: 人员追踪、入侵检测
- **交通分析**: 车辆计数、轨迹分析
- **火灾预警**: 火焰/烟雾追踪（本项目）
- **零售分析**: 顾客行为分析

## 参考资料

- 论文: [Simple Online and Realtime Tracking with a Deep Association Metric](https://arxiv.org/abs/1703.07402)
- 代码: [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime)
