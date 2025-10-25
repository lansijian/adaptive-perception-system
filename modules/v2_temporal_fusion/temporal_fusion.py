"""
时序融合模块 (Temporal Fusion Module - TFM)
处理连续视频帧，实现跨帧一致性追踪和动态特征聚合

核心创新:
- ConvLSTM单元处理空间-时序特征
- 多尺度时序融合
- 运动补偿机制
- 时序一致性损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class ConvLSTMCell(nn.Module):
    """
    卷积LSTM单元
    
    结合卷积和LSTM的优势，保留空间结构的同时建模时序依赖
    
    Args:
        input_channels (int): 输入特征通道数
        hidden_channels (int): 隐藏状态通道数
        kernel_size (int): 卷积核大小
    """
    
    def __init__(self, input_channels, hidden_channels, kernel_size=3):
        super(ConvLSTMCell, self).__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        padding = kernel_size // 2
        
        # 输入门、遗忘门、输出门、候选记忆的卷积
        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True
        )
        
        # 批归一化
        self.bn = nn.BatchNorm2d(4 * hidden_channels)
    
    def forward(self, x, hidden_state=None):
        """
        前向传播
        
        Args:
            x (Tensor): 输入特征 [B, C, H, W]
            hidden_state (tuple): (h, c) 隐藏状态和细胞状态
        
        Returns:
            tuple: (h_next, c_next) 下一时刻的状态
        """
        batch_size, _, height, width = x.size()
        
        # 初始化隐藏状态
        if hidden_state is None:
            h = torch.zeros(batch_size, self.hidden_channels, height, width,
                          device=x.device, dtype=x.dtype)
            c = torch.zeros(batch_size, self.hidden_channels, height, width,
                          device=x.device, dtype=x.dtype)
        else:
            h, c = hidden_state
        
        # 拼接输入和隐藏状态
        combined = torch.cat([x, h], dim=1)
        
        # 计算门控
        gates = self.conv(combined)
        gates = self.bn(gates)
        
        # 分离4个门
        i, f, o, g = torch.split(gates, self.hidden_channels, dim=1)
        
        # 应用激活函数
        i = torch.sigmoid(i)  # 输入门
        f = torch.sigmoid(f)  # 遗忘门
        o = torch.sigmoid(o)  # 输出门
        g = torch.tanh(g)     # 候选记忆
        
        # 更新细胞状态和隐藏状态
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next


class ConvLSTM(nn.Module):
    """
    多层卷积LSTM网络
    
    Args:
        input_channels (int): 输入通道数
        hidden_channels (list): 每层的隐藏通道数
        kernel_size (int): 卷积核大小
        num_layers (int): 层数
    """
    
    def __init__(self, input_channels, hidden_channels, kernel_size=3, num_layers=2):
        super(ConvLSTM, self).__init__()
        
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels if isinstance(hidden_channels, list) else [hidden_channels] * num_layers
        
        # 构建多层ConvLSTM
        self.cells = nn.ModuleList()
        for i in range(num_layers):
            in_ch = input_channels if i == 0 else self.hidden_channels[i-1]
            self.cells.append(
                ConvLSTMCell(in_ch, self.hidden_channels[i], kernel_size)
            )
    
    def forward(self, x_sequence, hidden_states=None):
        """
        处理序列
        
        Args:
            x_sequence (Tensor): [B, T, C, H, W] 输入序列
            hidden_states (list): 初始隐藏状态列表
        
        Returns:
            tuple: (输出序列, 最终隐藏状态)
        """
        batch_size, seq_len, _, height, width = x_sequence.size()
        
        # 初始化隐藏状态
        if hidden_states is None:
            hidden_states = [None] * self.num_layers
        
        # 存储每层每个时间步的输出
        layer_outputs = []
        
        for t in range(seq_len):
            x = x_sequence[:, t]
            
            # 逐层传播
            for layer_idx, cell in enumerate(self.cells):
                h, c = cell(x, hidden_states[layer_idx])
                hidden_states[layer_idx] = (h, c)
                x = h  # 下一层的输入
            
            layer_outputs.append(h)
        
        # 拼接所有时间步的输出
        output_sequence = torch.stack(layer_outputs, dim=1)  # [B, T, C, H, W]
        
        return output_sequence, hidden_states


class TemporalFusionModule(nn.Module):
    """
    时序融合模块 (核心创新)
    
    功能:
    1. 提取多帧时序特征
    2. 时序一致性建模
    3. 运动补偿
    4. 多尺度时序融合
    
    Args:
        feature_channels (int): YOLO特征通道数
        hidden_channels (int): LSTM隐藏通道数
        num_frames (int): 处理的帧数
        fusion_mode (str): 融合模式 ('lstm', 'attention', 'hybrid')
    """
    
    def __init__(self, 
                 feature_channels=256,
                 hidden_channels=128,
                 num_frames=8,
                 fusion_mode='hybrid'):
        super(TemporalFusionModule, self).__init__()
        
        self.feature_channels = feature_channels
        self.hidden_channels = hidden_channels
        self.num_frames = num_frames
        self.fusion_mode = fusion_mode
        
        # ConvLSTM处理时序
        self.conv_lstm = ConvLSTM(
            input_channels=feature_channels,
            hidden_channels=[hidden_channels, hidden_channels],
            kernel_size=3,
            num_layers=2
        )
        
        # 时序注意力
        if fusion_mode in ['attention', 'hybrid']:
            self.temporal_attention = TemporalAttention(hidden_channels)
        
        # 运动补偿模块
        self.motion_compensation = MotionCompensation(hidden_channels)
        
        # 特征融合
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, hidden_channels, 1),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, feature_channels, 1)
        )
        
        # 时序一致性约束
        self.consistency_weight = nn.Parameter(torch.tensor(0.1))
    
    def forward(self, frame_features):
        """
        前向传播
        
        Args:
            frame_features (Tensor): [B, T, C, H, W] 连续帧特征
        
        Returns:
            dict: {
                'fused_features': 融合后的特征,
                'temporal_states': 时序状态,
                'motion_flow': 运动流,
                'consistency_loss': 一致性损失
            }
        """
        batch_size, num_frames, channels, height, width = frame_features.size()
        
        # 1. ConvLSTM处理时序
        lstm_out, hidden_states = self.conv_lstm(frame_features)  # [B, T, H, H, W]
        
        # 2. 时序注意力（如果启用）
        if self.fusion_mode in ['attention', 'hybrid']:
            attended_features = self.temporal_attention(lstm_out)  # [B, H, H, W]
        else:
            # 简单平均
            attended_features = lstm_out.mean(dim=1)
        
        # 3. 运动补偿
        motion_flow, compensated_features = self.motion_compensation(
            frame_features[:, 0],  # 参考帧
            frame_features[:, -1]  # 当前帧
        )
        
        # 4. 融合LSTM特征和运动补偿特征
        fused = torch.cat([attended_features, compensated_features], dim=1)
        output_features = self.fusion_conv(fused)
        
        # 5. 计算时序一致性损失
        consistency_loss = self._compute_consistency_loss(lstm_out)
        
        return {
            'fused_features': output_features,
            'temporal_states': hidden_states,
            'motion_flow': motion_flow,
            'consistency_loss': consistency_loss
        }
    
    def _compute_consistency_loss(self, temporal_features):
        """
        计算时序一致性损失
        
        Args:
            temporal_features (Tensor): [B, T, C, H, W]
        
        Returns:
            Tensor: 一致性损失值
        """
        # 计算相邻帧特征的差异
        diffs = []
        for t in range(temporal_features.size(1) - 1):
            diff = F.mse_loss(temporal_features[:, t], temporal_features[:, t+1])
            diffs.append(diff)
        
        # 平均差异作为一致性损失
        consistency_loss = torch.mean(torch.stack(diffs))
        
        return consistency_loss * self.consistency_weight


class TemporalAttention(nn.Module):
    """
    时序注意力机制
    自动学习不同帧的重要性权重
    """
    
    def __init__(self, channels):
        super(TemporalAttention, self).__init__()
        
        self.query_conv = nn.Conv2d(channels, channels // 8, 1)
        self.key_conv = nn.Conv2d(channels, channels // 8, 1)
        self.value_conv = nn.Conv2d(channels, channels, 1)
        
        self.softmax = nn.Softmax(dim=1)
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        """
        Args:
            x (Tensor): [B, T, C, H, W]
        
        Returns:
            Tensor: [B, C, H, W] 注意力加权后的特征
        """
        batch_size, num_frames, channels, height, width = x.size()
        
        # 重塑为 [B*T, C, H, W]
        x_flat = x.view(batch_size * num_frames, channels, height, width)
        
        # 计算query, key, value
        query = self.query_conv(x_flat)
        key = self.key_conv(x_flat)
        value = self.value_conv(x_flat)
        
        # 重塑回时序维度
        query = query.view(batch_size, num_frames, -1)
        key = key.view(batch_size, num_frames, -1)
        value = value.view(batch_size, num_frames, channels, height * width)
        
        # 注意力权重
        attention = torch.bmm(query, key.transpose(1, 2))  # [B, T, T]
        attention = self.softmax(attention)
        
        # 应用注意力
        out = torch.bmm(attention, value.view(batch_size, num_frames, -1))
        out = out.view(batch_size, channels, height, width)
        
        # 残差连接
        out = self.gamma * out + x.mean(dim=1)
        
        return out


class MotionCompensation(nn.Module):
    """
    运动补偿模块
    估计帧间运动并补偿
    """
    
    def __init__(self, channels):
        super(MotionCompensation, self).__init__()
        
        # 运动估计网络
        self.motion_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels // 2, 3, padding=1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(),
            nn.Conv2d(channels // 2, 2, 3, padding=1),  # 输出光流(x, y)
            nn.Tanh()  # 限制范围
        )
        
        # 特征变换
        self.warp_conv = nn.Conv2d(channels, channels, 1)
    
    def forward(self, ref_frame, cur_frame):
        """
        Args:
            ref_frame (Tensor): [B, C, H, W] 参考帧
            cur_frame (Tensor): [B, C, H, W] 当前帧
        
        Returns:
            tuple: (motion_flow, compensated_features)
        """
        # 估计运动
        motion_input = torch.cat([ref_frame, cur_frame], dim=1)
        motion_flow = self.motion_net(motion_input)  # [B, 2, H, W]
        
        # 根据运动流变换特征
        compensated = self._warp_features(cur_frame, motion_flow)
        compensated = self.warp_conv(compensated)
        
        return motion_flow, compensated
    
    def _warp_features(self, features, flow):
        """
        根据光流变换特征
        
        Args:
            features (Tensor): [B, C, H, W]
            flow (Tensor): [B, 2, H, W]
        
        Returns:
            Tensor: 变换后的特征
        """
        batch_size, channels, height, width = features.size()
        
        # 创建网格
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, device=features.device),
            torch.arange(width, device=features.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=0).float()
        grid = grid.unsqueeze(0).repeat(batch_size, 1, 1, 1)
        
        # 应用光流
        warped_grid = grid + flow * 10  # 缩放光流
        
        # 归一化到[-1, 1]
        warped_grid[:, 0] = 2.0 * warped_grid[:, 0] / (width - 1) - 1.0
        warped_grid[:, 1] = 2.0 * warped_grid[:, 1] / (height - 1) - 1.0
        
        # 重排维度为[B, H, W, 2]
        warped_grid = warped_grid.permute(0, 2, 3, 1)
        
        # 采样
        warped_features = F.grid_sample(
            features,
            warped_grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        
        return warped_features


# 测试代码
if __name__ == '__main__':
    print("测试时序融合模块...")
    
    # 创建测试数据
    batch_size = 2
    num_frames = 8
    channels = 256
    height, width = 32, 32
    
    # 模拟连续帧特征
    frame_features = torch.randn(batch_size, num_frames, channels, height, width)
    
    # 创建TFM模块
    tfm = TemporalFusionModule(
        feature_channels=channels,
        hidden_channels=128,
        num_frames=num_frames,
        fusion_mode='hybrid'
    )
    
    # 前向传播
    outputs = tfm(frame_features)
    
    print(f"✅ 输入形状: {frame_features.shape}")
    print(f"✅ 融合特征形状: {outputs['fused_features'].shape}")
    print(f"✅ 运动流形状: {outputs['motion_flow'].shape}")
    print(f"✅ 一致性损失: {outputs['consistency_loss'].item():.4f}")
    
    print("\n✅ 时序融合模块测试成功!")
