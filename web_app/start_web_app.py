#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
垃圾识别网页应用启动脚本
Web Garbage Detection Application Launcher
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def check_requirements():
    """检查依赖包是否已安装"""
    print("🔍 检查依赖包...")
    
    required_packages = [
        'flask',
        'flask_cors', 
        'PIL',
        'cv2',
        'torch',
        'ultralytics',
        'numpy'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'flask_cors':
                __import__('flask_cors')
            elif package == 'PIL':
                __import__('PIL')
            elif package == 'cv2':
                __import__('cv2')
            else:
                __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  缺少依赖包: {', '.join(missing_packages)}")
        print("请运行以下命令安装：")
        print("pip install -r requirements.txt")
        print("pip install -r ../v2_requirements.txt")
        return False
    
    print("✅ 所有依赖包已安装")
    return True

def check_model_file():
    """检查模型文件是否存在"""
    print("\n🤖 检查模型文件...")
    
    current_dir = Path(__file__).parent
    model_path = current_dir / '..' / 'runs' / 'train_v2_complete' / 'v2_complete' / 'weights' / 'best.pt'
    
    if model_path.exists():
        print(f"✅ 模型文件存在: {model_path.absolute()}")
        print(f"📁 文件大小: {model_path.stat().st_size / 1024 / 1024:.1f} MB")
        return True
    else:
        print(f"❌ 模型文件不存在: {model_path.absolute()}")
        print("\n💡 解决方案:")
        print("1. 确保已完成V2模型训练")
        print("2. 运行训练脚本: python train_v2.py")
        print("3. 或使用预训练模型替换best.pt文件")
        return False

def create_directories():
    """创建必要的目录"""
    print("\n📁 创建应用目录...")
    
    current_dir = Path(__file__).parent
    directories = [
        current_dir / 'uploads',
        current_dir / 'static',
    ]
    
    for directory in directories:
        directory.mkdir(exist_ok=True)
        print(f"✅ {directory.name}/ 目录已准备")

def start_application():
    """启动Flask应用"""
    print("\n🚀 启动垃圾识别网页应用...")
    print("=" * 50)
    print("🌐 应用地址: http://localhost:5000")
    print("📱 移动端访问: http://你的IP地址:5000")
    print("🔧 调试模式: 已启用")
    print("=" * 50)
    print("\n💡 使用说明:")
    print("1. 打开浏览器访问上述地址")
    print("2. 上传包含垃圾的图片")
    print("3. 查看AI识别结果")
    print("4. 按 Ctrl+C 停止服务")
    print("\n⏰ 应用正在启动...")
    
    # 启动Flask应用
    try:
        from app import app
        app.run(debug=True, host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\n\n👋 应用已停止")
    except Exception as e:
        print(f"\n❌ 启动失败: {str(e)}")
        return False
    
    return True

def main():
    """主函数"""
    print("🗑️  V2智能垃圾识别网页应用")
    print("=" * 40)
    
    # 检查依赖
    if not check_requirements():
        return
    
    # 检查模型文件
    if not check_model_file():
        return
    
    # 创建目录
    create_directories()
    
    # 询问是否启动
    print("\n" + "=" * 40)
    choice = input("是否启动应用? (y/n): ").lower().strip()
    
    if choice in ['y', 'yes', '是', '']:
        start_application()
    else:
        print("👋 启动已取消")

if __name__ == "__main__":
    main()
