#!/usr/bin/env python3
"""
V2垃圾检测系统 - 根目录一键启动器
从项目根目录启动交互式训练脚本
"""

import os
import sys
import subprocess
from pathlib import Path

def main():
    """主函数"""
    print("🎮 V2垃圾检测系统 - 一键启动器")
    print("=" * 50)
    
    # 确保在项目根目录
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    # 启动脚本路径
    start_script = project_root / "scripts" / "training" / "start_v2_training.py"
    
    if not start_script.exists():
        print(f"❌ 启动脚本不存在: {start_script}")
        return
    
    print(f"📂 项目根目录: {project_root}")
    print(f"🎮 启动脚本: {start_script}")
    print("=" * 50)
    
    # 执行启动脚本
    cmd = [sys.executable, str(start_script)]
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
