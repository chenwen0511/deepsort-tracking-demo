#!/usr/bin/env python3
"""
DeepSORT + YOLO 目标追踪演示程序
支持火焰/烟雾检测追踪

使用方法:
    python track_demo.py --weights models/best.pt --source input_video.mp4

依赖安装:
    pip install ultralytics deep-sort-realtime opencv-python
"""

import cv2
import numpy as np
import argparse
import os
from datetime import datetime
from collections import defaultdict, deque

# 尝试导入 YOLO 和 DeepSORT
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    print("[WARNING] ultralytics 未安装，将使用模拟检测模式")
    print("[INFO] 安装命令: pip install ultralytics")

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DEEPSORT_AVAILABLE = True
except ImportError:
    DEEPSORT_AVAILABLE = False
    print("[WARNING] deep-sort-realtime 未安装")
    print("[INFO] 安装命令: pip install deep-sort-realtime")


class SimpleTracker:
    """简化版 IOU 追踪器（当 DeepSORT 不可用时使用）"""
    
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks = []
        self.frame_count = 0
        self._next_id = 1
    
    def iou(self, bbox1, bbox2):
        """计算两个边界框的 IOU"""
        x1, y1, x2, y2 = bbox1
        x3, y3, x4, y4 = bbox2
        
        xi1 = max(x1, x3)
        yi1 = max(y1, y3)
        xi2 = min(x2, x4)
        yi2 = min(y2, y4)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (x4 - x3) * (y4 - y3)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def update(self, detections):
        """更新追踪器"""
        self.frame_count += 1
        
        # 预测现有轨迹位置（简单假设位置不变）
        for track in self.tracks:
            track['age'] += 1
            track['time_since_update'] += 1
        
        # 匹配检测和轨迹
        matched = []
        unmatched_dets = list(range(len(detections)))
        unmatched_tracks = list(range(len(self.tracks)))
        
        # 计算 IOU 矩阵
        if len(self.tracks) > 0 and len(detections) > 0:
            iou_matrix = np.zeros((len(self.tracks), len(detections)))
            for i, track in enumerate(self.tracks):
                for j, det in enumerate(detections):
                    iou_matrix[i, j] = self.iou(track['bbox'], det['bbox'])
            
            # 贪婪匹配
            while unmatched_tracks and unmatched_dets:
                max_iou = 0
                max_i, max_j = -1, -1
                for i in unmatched_tracks:
                    for j in unmatched_dets:
                        if iou_matrix[i, j] > max_iou:
                            max_iou = iou_matrix[i, j]
                            max_i, max_j = i, j
                
                if max_iou < self.iou_threshold:
                    break
                
                # 更新匹配的轨迹
                self.tracks[max_i]['bbox'] = detections[max_j]['bbox']
                self.tracks[max_i]['class'] = detections[max_j]['class']
                self.tracks[max_i]['confidence'] = detections[max_j]['confidence']
                self.tracks[max_i]['hits'] += 1
                self.tracks[max_i]['time_since_update'] = 0
                matched.append((max_i, max_j))
                unmatched_tracks.remove(max_i)
                unmatched_dets.remove(max_j)
        
        # 未匹配的检测创建新轨迹
        for j in unmatched_dets:
            new_track = {
                'id': self._next_id,
                'bbox': detections[j]['bbox'],
                'class': detections[j]['class'],
                'confidence': detections[j]['confidence'],
                'hits': 1,
                'age': 1,
                'time_since_update': 0
            }
            self._next_id += 1
            self.tracks.append(new_track)
        
        # 删除过期轨迹
        self.tracks = [t for t in self.tracks if t['time_since_update'] <= self.max_age]
        
        # 返回确认的轨迹
        confirmed = [t for t in self.tracks if t['hits'] >= self.min_hits]
        return confirmed


class FireSmokeTracker:
    """火焰烟雾追踪器"""
    
    def __init__(self, weights_path=None, conf_threshold=0.3, use_deepsort=True):
        self.conf_threshold = conf_threshold
        self.class_names = {0: 'smoke', 1: 'fire', 2: 'box'}
        self.class_colors = {0: (128, 128, 128), 1: (0, 0, 255), 2: (0, 255, 0)}
        
        # 初始化检测器
        self.detector = None
        if ULTRALYTICS_AVAILABLE and weights_path and os.path.exists(weights_path):
            print(f"[INFO] 加载 YOLOv8 模型: {weights_path}")
            self.detector = YOLO(weights_path)
        else:
            print("[WARNING] 使用模拟检测模式")
        
        # 初始化追踪器
        if use_deepsort and DEEPSORT_AVAILABLE:
            print("[INFO] 使用 DeepSORT 追踪器")
            self.tracker = DeepSort(
                max_age=30, n_init=3, max_iou_distance=0.7,
                max_cosine_distance=0.2, nn_budget=100
            )
            self.use_deepsort = True
        else:
            print("[INFO] 使用简化 IOU 追踪器")
            self.tracker = SimpleTracker(max_age=30, min_hits=3)
            self.use_deepsort = False
        
        self.total_tracks = set()
        self.frame_count = 0
    
    def detect(self, frame):
        """检测目标"""
        if self.detector is None:
            # 模拟检测 - 在图像中心生成随机检测框
            h, w = frame.shape[:2]
            import random
            detections = []
            if random.random() > 0.5:
                x = w // 2 + random.randint(-50, 50)
                y = h // 2 + random.randint(-50, 50)
                detections.append({
                    'bbox': [x-30, y-30, x+30, y+30],
                    'confidence': 0.8,
                    'class': 1  # fire
                })
            return detections
        
        # YOLOv8 检测
        results = self.detector(frame, verbose=False)
        detections = []
        
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf < self.conf_threshold:
                    continue
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'class': cls_id
                })
        
        return detections
    
    def update_tracks(self, detections, frame):
        """更新追踪"""
        if self.use_deepsort:
            # DeepSORT 格式: [([x, y, w, h], conf, cls), ...]
            ds_dets = [(d['bbox'], d['confidence'], d['class']) for d in detections]
            tracks = self.tracker.update_tracks(ds_dets, frame=frame)
            
            confirmed = []
            for track in tracks:
                if not track.is_confirmed():
                    continue
                self.total_tracks.add(track.track_id)
                l, t, r, b = track.to_ltrb()
                confirmed.append({
                    'id': track.track_id,
                    'bbox': [int(l), int(t), int(r), int(b)],
                    'class': track.det_class if hasattr(track, 'det_class') else 0
                })
            return confirmed
        else:
            # 简化追踪器
            tracks = self.tracker.update(detections)
            for t in tracks:
                self.total_tracks.add(t['id'])
            return tracks
    
    def draw(self, frame, tracks):
        """绘制结果"""
        # 绘制追踪框
        for track in tracks:
            if self.use_deepsort:
                x1, y1, x2, y2 = track['bbox']
                tid, cls = track['id'], track['class']
            else:
                x1, y1, x2, y2 = track['bbox']
                tid, cls = track['id'], track['class']
            
            color = self.class_colors.get(cls, (0, 255, 0))
            name = self.class_names.get(cls, 'unknown')
            label = f"{name} ID:{tid}"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1-th-10), (x1+tw, y1), color, -1)
            cv2.putText(frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        
        # 绘制信息面板
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        smoke = sum(1 for t in tracks if t['class'] == 0)
        fire = sum(1 for t in tracks if t['class'] == 1)
        
        texts = [
            f"Frame: {self.frame_count}",
            f"Active: {len(tracks)}",
            f"Total: {len(self.total_tracks)}",
            f"Smoke: {smoke} | Fire: {fire}"
        ]
        for i, text in enumerate(texts):
            cv2.putText(frame, text, (20, 40+i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        
        return frame
    
    def process(self, input_path, output_path):
        """处理视频"""
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"[ERROR] 无法打开视频: {input_path}")
            return False
        
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"[INFO] 视频: {w}x{h} @ {fps}fps, {total}帧")
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        
        start = datetime.now()
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            detections = self.detect(frame)
            tracks = self.update_tracks(detections, frame)
            frame = self.draw(frame, tracks)
            writer.write(frame)
            
            if self.frame_count % 30 == 0 or self.frame_count == 1:
                elapsed = (datetime.now() - start).total_seconds()
                speed = self.frame_count / elapsed if elapsed > 0 else 0
                print(f"  处理中... {self.frame_count}/{total} 帧 ({speed:.1f} fps)")
        
        cap.release()
        writer.release()
        
        elapsed = (datetime.now() - start).total_seconds()
        print(f"[INFO] 完成! 用时 {elapsed:.1f}秒")
        print(f"[INFO] 输出: {output_path}")
        print(f"[INFO] 总追踪目标数: {len(self.total_tracks)}")
        return True


def main():
    parser = argparse.ArgumentParser(description='DeepSORT + YOLO 火焰烟雾追踪')
    parser.add_argument('--weights', default='models/best.pt', help='YOLOv8 权重路径')
    parser.add_argument('--source', default='input_video.mp4', help='输入视频路径')
    parser.add_argument('--output', default='output/tracked_video.mp4', help='输出视频路径')
    parser.add_argument('--conf', type=float, default=0.3, help='置信度阈值')
    parser.add_argument('--no-deepsort', action='store_true', help='不使用 DeepSORT')
    args = parser.parse_args()
    
    if not os.path.exists(args.source):
        print(f"[ERROR] 输入视频不存在: {args.source}")
        return 1
    
    tracker = FireSmokeTracker(
        args.weights if os.path.exists(args.weights) else None,
        args.conf,
        use_deepsort=not args.no_deepsort
    )
    
    success = tracker.process(args.source, args.output)
    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
