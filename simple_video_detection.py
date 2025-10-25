#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版视频实时检测脚本
基于YOLOv8的垃圾检测
"""

import cv2
from ultralytics import YOLO
import os
from pathlib import Path

# 加载训练好的YOLOv8模型
model_path = r"D:\rubbish_V2\runs\train_v2_complete\v2_complete\weights\best.pt"

# 如果上面路径不存在，尝试其他可能的路径
if not os.path.exists(model_path):
    alternative_paths = [
        r"D:\rubbish_V2\web_app\..\runs\train_v2_complete\v2_complete\weights\best.pt",
        r"D:\rubbish_V2\best.pt"
    ]
    for path in alternative_paths:
        if os.path.exists(path):
            model_path = path
            break

print(f"🤖 加载模型: {model_path}")
model = YOLO(model_path)

# 打开视频文件
video_path = r"D:\rubbish_V2\video\1.mp4"
print(f"📹 打开视频: {video_path}")
cap = cv2.VideoCapture(video_path)

# 检查视频是否成功打开
if not cap.isOpened():
    print("❌ 无法打开视频文件")
    exit()

# 获取视频信息
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"📊 视频信息: {width}x{height}, {fps:.1f}FPS")
print("🎯 开始检测 (按 'q' 退出)")

# 循环遍历视频帧
while cap.isOpened():
    # 从视频读取一帧
    success, frame = cap.read()
    
    if success:
        # 在帧上运行YOLOv8检测
        results = model(frame)
        
        # 输出检测结果
        if results[0].boxes is not None:
            print(f"检测到 {len(results[0].boxes)} 个目标")
        
        # 在帧上展示结果
        annotated_frame = results[0].plot()
        
        # 展示带注释的帧
        cv2.imshow("V2-DTFN 垃圾检测", annotated_frame)
        
        # 如果按下'q'则退出循环
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        # 如果视频结束则退出循环
        print("📹 视频播放完毕")
        break

# 释放视频捕获对象并关闭显示窗口
cap.release()
cv2.destroyAllWindows()
print("✅ 检测完成")
