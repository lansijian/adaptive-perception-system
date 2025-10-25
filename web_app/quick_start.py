#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速启动垃圾识别网页应用
Quick Start for Web Garbage Detection Application
"""

import os
import sys
from pathlib import Path

print("🗑️  V2智能垃圾识别网页应用 - 快速启动")
print("=" * 50)

# 检查模型文件
current_dir = Path(__file__).parent
model_path = current_dir / '..' / 'runs' / 'train_v2_complete' / 'v2_complete' / 'weights' / 'best.pt'

print(f"📍 当前目录: {current_dir}")
print(f"🤖 模型路径: {model_path}")

if model_path.exists():
    print("✅ 模型文件存在")
    file_size = model_path.stat().st_size / 1024 / 1024
    print(f"📦 模型大小: {file_size:.1f} MB")
else:
    print("❌ 模型文件不存在")
    print("💡 请确保已完成模型训练或将模型文件放置在正确位置")

# 创建必要目录
upload_dir = current_dir / 'uploads'
static_dir = current_dir / 'static'

upload_dir.mkdir(exist_ok=True)
static_dir.mkdir(exist_ok=True)

print(f"📁 uploads目录: {upload_dir}")
print(f"📁 static目录: {static_dir}")

print("\n🚀 启动Flask应用...")
print("🌐 访问地址: http://localhost:5000")
print("⚠️  按 Ctrl+C 停止服务")
print("=" * 50)

# 启动应用
if __name__ == "__main__":
    from app import app
    try:
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n👋 应用已停止")
    except Exception as e:
        print(f"\n❌ 启动失败: {e}")
        input("按Enter键退出...")
