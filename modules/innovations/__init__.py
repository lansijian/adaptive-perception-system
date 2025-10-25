"""
垃圾分类检测系统 - 创新模块包
包含注意力机制、损失函数、数据增强等创新组件
"""

from .attention import CoordinateAttention, CBAM
from .losses import FocalLoss, ImprovedLoss
from .augmentations import AdaptiveAugmentation
from .tta import TTAPredictor

__all__ = [
    'CoordinateAttention',
    'CBAM',
    'FocalLoss',
    'ImprovedLoss',
    'AdaptiveAugmentation',
    'TTAPredictor'
]

__version__ = '1.0.0'
__author__ = 'Rubbish Detection Innovation Team'
