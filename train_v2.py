#!/usr/bin/env python3
"""
V2垃圾检测系统 - 项目根目录训练入口
方便从根目录直接启动训练
"""

import os
import sys
import subprocess
from pathlib import Path

def main():
    """主函数"""
    print("🚀 V2垃圾检测系统 - 根目录启动器")
    print("=" * 50)
    
    # 确保在项目根目录
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    # 训练脚本路径
    train_script = project_root / "scripts" / "training" / "train_v2_complete.py"
    
    if not train_script.exists():
        print(f"❌ 训练脚本不存在: {train_script}")
        return
    
    print(f"📂 项目根目录: {project_root}")
    print(f"🚀 训练脚本: {train_script}")
    print("=" * 50)
    
    # 转发所有命令行参数
    cmd = [sys.executable, str(train_script)] + sys.argv[1:]
    
    print(f"🎯 执行命令: {' '.join(cmd)}")
    print("=" * 50)
    
    # 执行训练
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
