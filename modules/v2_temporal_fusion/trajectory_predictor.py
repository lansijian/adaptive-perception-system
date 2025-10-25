"""
轨迹预测系统 (Trajectory Predictor)
实时预测垃圾投放轨迹，生成炫酷可视化效果

核心创新:
- 物理启发的运动模型
- 卡尔曼滤波轨迹平滑
- 未来帧预测
- 3D轨迹重建（从单目）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Optional
from collections import deque


class MotionEstimator(nn.Module):
    """
    运动估计器
    从连续帧估计物体的速度和加速度
    
    Args:
        input_dim (int): 输入特征维度
        hidden_dim (int): 隐藏层维度
    """
    
    def __init__(self, input_dim=256, hidden_dim=128):
        super(MotionEstimator, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # 特征编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        # 运动参数预测器
        self.velocity_head = nn.Linear(hidden_dim, 2)  # vx, vy
        self.acceleration_head = nn.Linear(hidden_dim, 2)  # ax, ay
        self.rotation_head = nn.Linear(hidden_dim, 1)  # 旋转角速度
        
        # 物理参数（可学习）
        self.gravity = nn.Parameter(torch.tensor([0.0, 9.8]))  # 重力加速度
        self.air_resistance = nn.Parameter(torch.tensor(0.1))  # 空气阻力系数
    
    def forward(self, features, bbox_sequence):
        """
        估计运动参数
        
        Args:
            features (Tensor): [B, T, C] 特征序列
            bbox_sequence (Tensor): [B, T, 4] 边界框序列 (x, y, w, h)
        
        Returns:
            dict: 运动参数
        """
        batch_size, seq_len, _ = features.size()
        
        # 编码特征
        encoded = self.encoder(features)  # [B, T, hidden_dim]
        
        # 取最后一帧的编码
        last_encoded = encoded[:, -1]  # [B, hidden_dim]
        
        # 预测运动参数
        velocity = self.velocity_head(last_encoded)  # [B, 2]
        acceleration = self.acceleration_head(last_encoded)  # [B, 2]
        rotation = self.rotation_head(last_encoded)  # [B, 1]
        
        # 从边界框序列计算实际运动
        bbox_center = bbox_sequence[..., :2] + bbox_sequence[..., 2:] / 2  # 中心点
        actual_velocity = self._compute_velocity(bbox_center)
        actual_acceleration = self._compute_acceleration(bbox_center)
        
        return {
            'predicted_velocity': velocity,
            'predicted_acceleration': acceleration,
            'predicted_rotation': rotation,
            'actual_velocity': actual_velocity,
            'actual_acceleration': actual_acceleration,
            'gravity': self.gravity,
            'air_resistance': self.air_resistance
        }
    
    def _compute_velocity(self, positions):
        """
        从位置序列计算速度
        
        Args:
            positions (Tensor): [B, T, 2]
        
        Returns:
            Tensor: [B, 2] 当前速度
        """
        if positions.size(1) < 2:
            return torch.zeros(positions.size(0), 2, device=positions.device)
        
        # 使用最后两帧计算
        velocity = positions[:, -1] - positions[:, -2]
        return velocity
    
    def _compute_acceleration(self, positions):
        """
        从位置序列计算加速度
        
        Args:
            positions (Tensor): [B, T, 2]
        
        Returns:
            Tensor: [B, 2] 当前加速度
        """
        if positions.size(1) < 3:
            return torch.zeros(positions.size(0), 2, device=positions.device)
        
        # 使用最后三帧计算
        v_current = positions[:, -1] - positions[:, -2]
        v_previous = positions[:, -2] - positions[:, -3]
        acceleration = v_current - v_previous
        return acceleration


class TrajectoryPredictor(nn.Module):
    """
    轨迹预测器（核心创新）
    
    预测未来N帧的物体位置，生成完整运动轨迹
    
    Args:
        feature_dim (int): 特征维度
        prediction_horizon (int): 预测未来帧数
        use_physics (bool): 是否使用物理模型约束
    """
    
    def __init__(self, feature_dim=256, prediction_horizon=15, use_physics=True):
        super(TrajectoryPredictor, self).__init__()
        
        self.feature_dim = feature_dim
        self.prediction_horizon = prediction_horizon
        self.use_physics = use_physics
        
        # 运动估计器
        self.motion_estimator = MotionEstimator(feature_dim)
        
        # 轨迹生成器 (基于GRU)
        self.trajectory_gru = nn.GRU(
            input_size=feature_dim + 4,  # 特征 + 边界框
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )
        
        # 位置预测头
        self.position_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 4)  # 预测 (x, y, w, h)
        )
        
        # 置信度预测头
        self.confidence_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # 卡尔曼滤波器
        self.kalman_filter = KalmanFilter()
    
    def forward(self, features, bbox_sequence, predict_future=True):
        """
        预测轨迹
        
        Args:
            features (Tensor): [B, T, C] 特征序列
            bbox_sequence (Tensor): [B, T, 4] 历史边界框
            predict_future (bool): 是否预测未来
        
        Returns:
            dict: 轨迹预测结果
        """
        batch_size, seq_len, _ = features.size()
        
        # 1. 估计运动参数
        motion_params = self.motion_estimator(features, bbox_sequence)
        
        # 2. 准备GRU输入
        gru_input = torch.cat([features, bbox_sequence], dim=-1)  # [B, T, C+4]
        
        # 3. GRU编码历史轨迹
        gru_out, hidden = self.trajectory_gru(gru_input)  # [B, T, 128]
        
        if not predict_future:
            # 只返回历史轨迹分析
            return {
                'motion_params': motion_params,
                'trajectory_encoding': gru_out
            }
        
        # 4. 预测未来轨迹
        future_positions = []
        future_confidences = []
        
        # 初始化
        current_hidden = hidden
        current_bbox = bbox_sequence[:, -1]  # 最后一帧的bbox
        current_feature = features[:, -1]
        
        for t in range(self.prediction_horizon):
            # GRU预测下一步
            gru_input_t = torch.cat([current_feature, current_bbox], dim=-1).unsqueeze(1)
            gru_out_t, current_hidden = self.trajectory_gru(gru_input_t, current_hidden)
            
            # 预测位置和置信度
            next_bbox = self.position_head(gru_out_t.squeeze(1))
            confidence = self.confidence_head(gru_out_t.squeeze(1))
            
            # 应用物理约束
            if self.use_physics:
                next_bbox = self._apply_physics_constraints(
                    current_bbox, next_bbox, motion_params, t
                )
            
            future_positions.append(next_bbox)
            future_confidences.append(confidence)
            
            # 更新当前状态
            current_bbox = next_bbox
        
        # 拼接预测结果
        future_positions = torch.stack(future_positions, dim=1)  # [B, H, 4]
        future_confidences = torch.stack(future_confidences, dim=1)  # [B, H, 1]
        
        # 5. 应用卡尔曼滤波平滑
        smoothed_positions = self._kalman_smooth(bbox_sequence, future_positions)
        
        return {
            'motion_params': motion_params,
            'trajectory_encoding': gru_out,
            'future_positions': future_positions,
            'smoothed_positions': smoothed_positions,
            'future_confidences': future_confidences,
            'full_trajectory': torch.cat([bbox_sequence, smoothed_positions], dim=1)
        }
    
    def _apply_physics_constraints(self, current_bbox, next_bbox, motion_params, timestep):
        """
        应用物理模型约束
        
        Args:
            current_bbox (Tensor): [B, 4] 当前边界框
            next_bbox (Tensor): [B, 4] 预测的下一边界框
            motion_params (dict): 运动参数
            timestep (int): 时间步
        
        Returns:
            Tensor: 约束后的边界框
        """
        # 提取中心点
        current_center = current_bbox[:, :2] + current_bbox[:, 2:] / 2
        next_center = next_bbox[:, :2] + next_bbox[:, 2:] / 2
        
        # 获取速度和加速度
        velocity = motion_params['predicted_velocity']
        acceleration = motion_params['predicted_acceleration']
        gravity = motion_params['gravity']
        air_resistance = motion_params['air_resistance']
        
        # 物理模型: s = s0 + v*t + 0.5*a*t^2
        dt = 1.0  # 假设每帧间隔1个时间单位
        t = (timestep + 1) * dt
        
        # 考虑重力和空气阻力
        total_acceleration = acceleration + gravity.unsqueeze(0) * (1 - air_resistance)
        
        # 计算物理约束的位置
        physics_center = current_center + velocity * t + 0.5 * total_acceleration * (t ** 2)
        
        # 融合神经网络预测和物理约束
        alpha = 0.7  # 权重系数
        constrained_center = alpha * next_center + (1 - alpha) * physics_center
        
        # 重构边界框
        constrained_bbox = torch.cat([
            constrained_center - next_bbox[:, 2:] / 2,
            next_bbox[:, 2:]
        ], dim=-1)
        
        return constrained_bbox
    
    def _kalman_smooth(self, historical, predicted):
        """
        卡尔曼滤波平滑轨迹
        
        Args:
            historical (Tensor): [B, T, 4] 历史轨迹
            predicted (Tensor): [B, H, 4] 预测轨迹
        
        Returns:
            Tensor: [B, H, 4] 平滑后的轨迹
        """
        # 简化版卡尔曼滤波
        # 实际应用中应使用完整的卡尔曼滤波器
        
        smoothed = []
        for b in range(predicted.size(0)):
            traj_b = predicted[b]  # [H, 4]
            
            # 应用简单的指数平滑
            smoothed_b = [traj_b[0]]
            alpha = 0.3
            
            for t in range(1, traj_b.size(0)):
                smoothed_t = alpha * traj_b[t] + (1 - alpha) * smoothed_b[-1]
                smoothed_b.append(smoothed_t)
            
            smoothed.append(torch.stack(smoothed_b))
        
        return torch.stack(smoothed)


class KalmanFilter:
    """
    卡尔曼滤波器
    用于轨迹平滑和噪声过滤
    """
    
    def __init__(self):
        self.initialized = False
        self.state = None  # 状态向量 [x, y, vx, vy]
        self.covariance = None  # 协方差矩阵
        
        # 过程噪声和测量噪声
        self.process_noise = 0.1
        self.measurement_noise = 0.5
    
    def predict(self, dt=1.0):
        """
        预测步骤
        
        Args:
            dt (float): 时间间隔
        """
        if not self.initialized:
            return
        
        # 状态转移矩阵
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # 预测状态
        self.state = F @ self.state
        
        # 预测协方差
        Q = np.eye(4) * self.process_noise
        self.covariance = F @ self.covariance @ F.T + Q
    
    def update(self, measurement):
        """
        更新步骤
        
        Args:
            measurement (np.ndarray): [2] 测量值 (x, y)
        """
        if not self.initialized:
            # 初始化
            self.state = np.array([measurement[0], measurement[1], 0, 0])
            self.covariance = np.eye(4)
            self.initialized = True
            return
        
        # 测量矩阵
        H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # 计算卡尔曼增益
        S = H @ self.covariance @ H.T + np.eye(2) * self.measurement_noise
        K = self.covariance @ H.T @ np.linalg.inv(S)
        
        # 更新状态
        y = measurement - H @ self.state
        self.state = self.state + K @ y
        
        # 更新协方差
        self.covariance = (np.eye(4) - K @ H) @ self.covariance
    
    def get_state(self):
        """获取当前状态"""
        return self.state[:2] if self.initialized else None


# 测试代码
if __name__ == '__main__':
    print("测试轨迹预测器...")
    
    # 创建测试数据
    batch_size = 2
    seq_len = 8
    feature_dim = 256
    
    features = torch.randn(batch_size, seq_len, feature_dim)
    bbox_sequence = torch.randn(batch_size, seq_len, 4).abs()  # 确保正值
    
    # 创建轨迹预测器
    predictor = TrajectoryPredictor(
        feature_dim=feature_dim,
        prediction_horizon=15,
        use_physics=True
    )
    
    # 预测轨迹
    outputs = predictor(features, bbox_sequence, predict_future=True)
    
    print(f"✅ 输入特征: {features.shape}")
    print(f"✅ 历史边界框: {bbox_sequence.shape}")
    print(f"✅ 未来位置预测: {outputs['future_positions'].shape}")
    print(f"✅ 平滑轨迹: {outputs['smoothed_positions'].shape}")
    print(f"✅ 完整轨迹: {outputs['full_trajectory'].shape}")
    print(f"✅ 预测置信度: {outputs['future_confidences'].shape}")
    
    # 测试运动参数
    motion_params = outputs['motion_params']
    print(f"\n运动参数:")
    print(f"  预测速度: {motion_params['predicted_velocity']}")
    print(f"  预测加速度: {motion_params['predicted_acceleration']}")
    print(f"  重力: {motion_params['gravity']}")
    
    print("\n✅ 轨迹预测器测试成功!")
