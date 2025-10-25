"""
V2 时序融合垃圾检测系统 - 简化版
基于test_simple.py的成功配置，逐步添加V2特性
"""

import argparse
import os
from ultralytics import YOLO, settings
from ultralytics.utils import LOGGER

def main():
    """V2主训练函数 - 简化版"""
    
    # 修复YOLO数据集路径设置（从test_simple.py复制）
    current_dir = os.getcwd()
    settings.update({'datasets_dir': current_dir})
    LOGGER.info(f"✅ 已设置YOLO数据集目录为: {current_dir}")
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='V2 时序融合垃圾检测训练 - 简化版')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch', type=int, default=8, help='批次大小')
    parser.add_argument('--device', type=str, default='0', help='训练设备')
    parser.add_argument('--data', type=str, default='rubbish2025/Mydataset/Myvoc.yaml', help='数据集配置')
    parser.add_argument('--model', type=str, default='yolov8n.pt', help='基础模型')
    args = parser.parse_args()
    
    LOGGER.info("=" * 80)
    LOGGER.info("🚀 V2 时序融合垃圾检测系统 - 简化版训练")
    LOGGER.info("=" * 80)
    
    LOGGER.info(f"📋 训练配置:")
    LOGGER.info(f"  数据集: {args.data}")
    LOGGER.info(f"  模型: {args.model}")
    LOGGER.info(f"  轮数: {args.epochs}")
    LOGGER.info(f"  批次: {args.batch}")
    LOGGER.info(f"  设备: {args.device}")
    
    # 加载YOLO模型
    LOGGER.info(f"\n📥 加载YOLOv8模型: {args.model}")
    model = YOLO(args.model)
    
    LOGGER.info("\n✅ V2特性（简化版）:")
    LOGGER.info("  🔹 基于test_simple.py的稳定配置")
    LOGGER.info("  🔹 逐步添加V2增强特性")
    
    # 开始训练 - 使用test_simple.py的成功配置
    LOGGER.info("\n🏋️ 开始简化版V2训练...")
    LOGGER.info("=" * 80)
    
    try:
        # 第一阶段：使用test_simple.py相同的基础配置
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            imgsz=640,
            verbose=True,
            
            # 只添加最基本的V2改进
            optimizer='AdamW',  # V2优化器
            lr0=0.001,          # V2学习率
            patience=50,        # 早停
            save=True,          # 保存模型
            plots=True,         # 生成图表
            
            # 项目设置
            project='runs/train_v2_simple',
            name='v2_simple',
            exist_ok=True
        )
        
        LOGGER.info("\n" + "=" * 80)
        LOGGER.info("✅ V2简化版训练完成!")
        LOGGER.info("=" * 80)
        
        LOGGER.info("\n📊 训练结果:")
        LOGGER.info(f"  最佳模型: runs/train_v2_simple/v2_simple/weights/best.pt")
        LOGGER.info(f"  最终模型: runs/train_v2_simple/v2_simple/weights/last.pt")
        LOGGER.info(f"  训练图表: runs/train_v2_simple/v2_simple/results.png")
        
        return results
        
    except Exception as e:
        LOGGER.error(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == '__main__':
    main()
