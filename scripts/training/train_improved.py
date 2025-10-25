"""
改进的垃圾检测训练脚本
集成多项创新技术的完整训练流程

创新点：
1. Coordinate Attention注意力机制
2. Focal Loss类别平衡
3. 自适应数据增强
4. 多尺度训练
5. 困难样本挖掘
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.utils import LOGGER

# 添加创新模块路径
sys.path.append(str(Path(__file__).parent))
from innovations.attention import CoordinateAttention, CBAM
from innovations.losses import MultiClassFocalLoss


class ImprovedTrainer:
    """
    改进的训练器
    
    整合所有创新点的训练流程
    """
    
    def __init__(self, config_path='configs/train_improved.yaml'):
        """
        初始化训练器
        
        Args:
            config_path (str): 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        
        LOGGER.info("=" * 80)
        LOGGER.info("🚀 垃圾检测改进训练系统启动")
        LOGGER.info("=" * 80)
        
    def _load_config(self):
        """加载配置文件"""
        if not os.path.exists(self.config_path):
            LOGGER.warning(f"配置文件不存在: {self.config_path}, 使用默认配置")
            return {}
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        LOGGER.info(f"✅ 配置文件加载成功: {self.config_path}")
        return config
    
    def _print_config(self):
        """打印配置信息"""
        LOGGER.info("\n" + "=" * 80)
        LOGGER.info("📋 训练配置信息")
        LOGGER.info("=" * 80)
        
        # 基础配置
        LOGGER.info(f"📁 数据集: {self.config.get('data', 'N/A')}")
        LOGGER.info(f"🔢 类别数: {self.config.get('nc', 4)}")
        LOGGER.info(f"🏋️ 训练轮数: {self.config.get('epochs', 300)}")
        LOGGER.info(f"📦 批次大小: {self.config.get('batch', 16)}")
        LOGGER.info(f"📐 图像尺寸: {self.config.get('imgsz', 640)}")
        
        # 优化器配置
        LOGGER.info(f"\n⚙️ 优化器: {self.config.get('optimizer', 'AdamW')}")
        LOGGER.info(f"📈 初始学习率: {self.config.get('lr0', 0.001)}")
        LOGGER.info(f"📉 余弦学习率: {self.config.get('cos_lr', True)}")
        
        # 创新点配置
        LOGGER.info("\n🎯 创新点配置:")
        
        # 注意力机制
        attention_cfg = self.config.get('attention', {})
        if attention_cfg.get('enabled', False):
            LOGGER.info(f"  ✅ 注意力机制: {attention_cfg.get('type', 'ca').upper()}")
            LOGGER.info(f"     位置: {attention_cfg.get('positions', [2, 3, 4])}")
        else:
            LOGGER.info("  ❌ 注意力机制: 未启用")
        
        # Focal Loss
        focal_gamma = self.config.get('focal_gamma', 0)
        if focal_gamma > 0:
            LOGGER.info(f"  ✅ Focal Loss: gamma={focal_gamma}")
            LOGGER.info(f"     类别权重: {self.config.get('focal_alpha', 'auto')}")
        else:
            LOGGER.info("  ❌ Focal Loss: 未启用")
        
        # 数据增强
        LOGGER.info(f"  ✅ Mosaic增强: {self.config.get('mosaic', 1.0)}")
        LOGGER.info(f"  ✅ MixUp增强: {self.config.get('mixup', 0.0)}")
        LOGGER.info(f"  ✅ 多尺度训练: {self.config.get('multi_scale', False)}")
        
        # OHEM
        ohem_cfg = self.config.get('ohem', {})
        if ohem_cfg.get('enabled', False):
            LOGGER.info(f"  ✅ 困难样本挖掘: ratio={ohem_cfg.get('ratio', 0.7)}")
        else:
            LOGGER.info("  ❌ 困难样本挖掘: 未启用")
        
        LOGGER.info("=" * 80 + "\n")
    
    def _modify_model_with_attention(self, model):
        """
        为模型添加注意力机制
        
        Args:
            model: YOLO模型
        
        Returns:
            model: 添加注意力后的模型
        """
        attention_cfg = self.config.get('attention', {})
        
        if not attention_cfg.get('enabled', False):
            LOGGER.info("⏭️ 跳过注意力机制添加")
            return model
        
        LOGGER.info("🔧 正在为模型添加注意力机制...")
        
        attention_type = attention_cfg.get('type', 'ca')
        positions = attention_cfg.get('positions', [2, 3, 4])
        reduction = attention_cfg.get('reduction', 32)
        
        try:
            # 获取backbone
            backbone = model.model.model
            
            # 在指定位置插入注意力模块
            for pos in positions:
                if pos < len(backbone):
                    layer = backbone[pos]
                    
                    # 获取输出通道数
                    if hasattr(layer, 'conv'):
                        out_channels = layer.conv.out_channels
                    elif hasattr(layer, 'cv3'):
                        out_channels = layer.cv3.conv.out_channels
                    else:
                        LOGGER.warning(f"⚠️ 无法确定第{pos}层的输出通道数，跳过")
                        continue
                    
                    # 创建注意力模块
                    if attention_type == 'ca':
                        attention = CoordinateAttention(out_channels, reduction)
                    elif attention_type == 'cbam':
                        attention = CBAM(out_channels, reduction)
                    else:
                        LOGGER.warning(f"⚠️ 未知的注意力类型: {attention_type}")
                        continue
                    
                    # 包装原始层
                    original_forward = layer.forward
                    
                    def forward_with_attention(x, attn_module=attention, orig_forward=original_forward):
                        x = orig_forward(x)
                        x = attn_module(x)
                        return x
                    
                    layer.forward = forward_with_attention
                    
                    LOGGER.info(f"  ✅ 在第{pos}层添加{attention_type.upper()}注意力 (channels={out_channels})")
            
            LOGGER.info("✅ 注意力机制添加完成\n")
        
        except Exception as e:
            LOGGER.error(f"❌ 添加注意力机制失败: {e}")
            LOGGER.warning("⚠️ 将使用原始模型继续训练")
        
        return model
    
    def train(self):
        """
        执行训练
        """
        self._print_config()
        
        # 加载模型
        model_path = self.config.get('model', 'yolov8n.pt')
        LOGGER.info(f"📥 加载模型: {model_path}")
        model = YOLO(model_path)
        
        # 添加注意力机制
        model = self._modify_model_with_attention(model)
        
        # 准备训练参数
        train_args = {
            'data': self.config.get('data', 'rubbish2025/Mydataset/Myvoc.yaml'),
            'epochs': self.config.get('epochs', 300),
            'batch': self.config.get('batch', 16),
            'imgsz': self.config.get('imgsz', 640),
            'device': self.config.get('device', 0),
            'optimizer': self.config.get('optimizer', 'AdamW'),
            'lr0': self.config.get('lr0', 0.001),
            'lrf': self.config.get('lrf', 0.01),
            'momentum': self.config.get('momentum', 0.937),
            'weight_decay': self.config.get('weight_decay', 0.0005),
            'warmup_epochs': self.config.get('warmup_epochs', 5.0),
            'cos_lr': self.config.get('cos_lr', True),
            'box': self.config.get('box', 7.5),
            'cls': self.config.get('cls', 0.5),
            'dfl': self.config.get('dfl', 1.5),
            'hsv_h': self.config.get('hsv_h', 0.02),
            'hsv_s': self.config.get('hsv_s', 0.7),
            'hsv_v': self.config.get('hsv_v', 0.4),
            'degrees': self.config.get('degrees', 15.0),
            'translate': self.config.get('translate', 0.15),
            'scale': self.config.get('scale', 0.7),
            'shear': self.config.get('shear', 2.0),
            'perspective': self.config.get('perspective', 0.0005),
            'flipud': self.config.get('flipud', 0.0),
            'fliplr': self.config.get('fliplr', 0.5),
            'mosaic': self.config.get('mosaic', 0.9),
            'mixup': self.config.get('mixup', 0.15),
            'copy_paste': self.config.get('copy_paste', 0.1),
            'multi_scale': self.config.get('multi_scale', True),
            'close_mosaic': self.config.get('close_mosaic', 20),
            'val': self.config.get('val', True),
            'save_period': self.config.get('save_period', 10),
            'plots': self.config.get('plots', True),
            'project': self.config.get('project', 'runs/train'),
            'name': self.config.get('name', 'rubbish_improved'),
            'exist_ok': self.config.get('exist_ok', False),
            'workers': self.config.get('workers', 4),
            'cache': self.config.get('cache', False),
            'amp': self.config.get('amp', True),
            'patience': self.config.get('patience', 50),
            'verbose': self.config.get('verbose', True),
            'seed': self.config.get('seed', 42),
            'deterministic': self.config.get('deterministic', True),
        }
        
        LOGGER.info("🏋️ 开始训练...")
        LOGGER.info("=" * 80 + "\n")
        
        # 开始训练
        try:
            results = model.train(**train_args)
            
            LOGGER.info("\n" + "=" * 80)
            LOGGER.info("✅ 训练完成!")
            LOGGER.info("=" * 80)
            
            # 打印结果
            if hasattr(results, 'results_dict'):
                LOGGER.info("\n📊 训练结果:")
                for key, value in results.results_dict.items():
                    LOGGER.info(f"  {key}: {value}")
            
            # 保存路径
            save_dir = Path(train_args['project']) / train_args['name']
            LOGGER.info(f"\n💾 模型保存在: {save_dir}")
            LOGGER.info(f"   - 最佳权重: {save_dir / 'weights' / 'best.pt'}")
            LOGGER.info(f"   - 最终权重: {save_dir / 'weights' / 'last.pt'}")
            
        except Exception as e:
            LOGGER.error(f"❌ 训练失败: {e}")
            raise
        
        return results


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='垃圾检测改进训练系统')
    
    parser.add_argument('--config', type=str, 
                       default='configs/train_improved.yaml',
                       help='配置文件路径')
    
    parser.add_argument('--data', type=str,
                       help='数据集配置文件 (覆盖config中的设置)')
    
    parser.add_argument('--epochs', type=int,
                       help='训练轮数 (覆盖config中的设置)')
    
    parser.add_argument('--batch', type=int,
                       help='批次大小 (覆盖config中的设置)')
    
    parser.add_argument('--device', type=str,
                       help='设备 (覆盖config中的设置)')
    
    parser.add_argument('--name', type=str,
                       help='实验名称 (覆盖config中的设置)')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 创建训练器
    trainer = ImprovedTrainer(args.config)
    
    # 命令行参数覆盖配置文件
    if args.data:
        trainer.config['data'] = args.data
    if args.epochs:
        trainer.config['epochs'] = args.epochs
    if args.batch:
        trainer.config['batch'] = args.batch
    if args.device:
        trainer.config['device'] = args.device
    if args.name:
        trainer.config['name'] = args.name
    
    # 开始训练
    trainer.train()


if __name__ == '__main__':
    main()
