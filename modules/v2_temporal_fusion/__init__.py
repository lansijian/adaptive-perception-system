"""
V2 时序融合垃圾检测系统
Dynamic Temporal Fusion Network with Zero-Shot Adaptation

核心创新:
1. 时序融合模块 (TFM) - 跨帧一致性追踪
2. CLIP零样本适配 - 在线学习新类型
3. 轨迹预测系统 - 运动预测
4. 动态可视化 - 炫酷演示效果
5. 知识蒸馏 - 边缘部署
"""

__version__ = "2.0.0"
__author__ = "Advanced Rubbish Detection Team"

from .temporal_fusion import TemporalFusionModule, ConvLSTM
from .zero_shot_adapter import CLIPAdapter, ZeroShotClassifier
from .trajectory_predictor import TrajectoryPredictor, MotionEstimator
from .visualizer import DynamicVisualizer, TrajectoryHeatmap
from .distillation import KnowledgeDistiller, StudentModel

__all__ = [
    'TemporalFusionModule',
    'ConvLSTM',
    'CLIPAdapter',
    'ZeroShotClassifier',
    'TrajectoryPredictor',
    'MotionEstimator',
    'DynamicVisualizer',
    'TrajectoryHeatmap',
    'KnowledgeDistiller',
    'StudentModel'
]
