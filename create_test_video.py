#!/usr/bin/env python3
"""
生成示例测试视频
用于在没有真实视频时测试 DeepSORT 追踪功能
"""

import cv2
import numpy as np

def create_test_video(output_path='input_video.mp4', duration=5, fps=30):
    """
    创建一个模拟火焰/烟雾场景的测试视频
    
    Args:
        output_path: 输出视频路径
        duration: 视频时长（秒）
        fps: 帧率
    """
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    total_frames = duration * fps
    
    # 初始位置和速度
    fire1 = {'x': 100, 'y': 300, 'vx': 2, 'vy': -1, 'w': 60, 'h': 80}
    fire2 = {'x': 400, 'y': 250, 'vx': -1.5, 'vy': 0.5, 'w': 50, 'h': 70}
    smoke1 = {'x': 300, 'y': 150, 'vx': 1, 'vy': -2, 'w': 80, 'h': 60}
    
    print(f"正在生成测试视频: {output_path}")
    print(f"时长: {duration}s, 帧率: {fps}fps, 分辨率: {width}x{height}")
    
    for frame_idx in range(total_frames):
        # 创建黑色背景
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 更新位置（添加一些随机扰动）
        fire1['x'] += fire1['vx'] + np.random.randint(-1, 2)
        fire1['y'] += fire1['vy'] + np.random.randint(-1, 2)
        fire2['x'] += fire2['vx'] + np.random.randint(-1, 2)
        fire2['y'] += fire2['vy'] + np.random.randint(-1, 2)
        smoke1['x'] += smoke1['vx'] + np.random.randint(-2, 3)
        smoke1['y'] += smoke1['vy'] + np.random.randint(-1, 2)
        
        # 边界反弹
        for obj in [fire1, fire2, smoke1]:
            if obj['x'] < 0 or obj['x'] + obj['w'] > width:
                obj['vx'] *= -1
            if obj['y'] < 0 or obj['y'] + obj['h'] > height:
                obj['vy'] *= -1
        
        # 绘制火焰（红色/橙色）
        for obj, color_base in [(fire1, (0, 100, 255)), (fire2, (0, 150, 255))]:
            x, y, w, h = int(obj['x']), int(obj['y']), obj['w'], obj['h']
            # 添加闪烁效果
            flicker = np.random.randint(-30, 30)
            color = (
                max(0, min(255, color_base[0] + flicker)),
                max(0, min(255, color_base[1] + flicker)),
                max(0, min(255, color_base[2] + flicker))
            )
            cv2.ellipse(frame, (x + w//2, y + h//2), (w//2, h//2), 
                       0, 0, 360, color, -1)
        
        # 绘制烟雾（灰色）
        x, y, w, h = int(smoke1['x']), int(smoke1['y']), smoke1['w'], smoke1['h']
        gray_val = 100 + np.random.randint(-20, 20)
        cv2.ellipse(frame, (x + w//2, y + h//2), (w//2, h//2),
                   0, 0, 360, (gray_val, gray_val, gray_val), -1)
        
        # 添加帧编号
        cv2.putText(frame, f'Frame: {frame_idx}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame)
        
        if frame_idx % 30 == 0:
            print(f"生成进度: {frame_idx}/{total_frames}")
    
    out.release()
    print(f"\n测试视频已保存: {output_path}")
    print("注意: 这是一个模拟视频，用于测试代码运行，不代表真实检测效果")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='input_video.mp4')
    parser.add_argument('--duration', type=int, default=5)
    parser.add_argument('--fps', type=int, default=30)
    args = parser.parse_args()
    
    create_test_video(args.output, args.duration, args.fps)
