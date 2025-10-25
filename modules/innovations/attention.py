"""
注意力机制模块
实现 Coordinate Attention 和 CBAM 注意力机制
用于增强YOLOv8对垃圾目标关键特征的关注能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordinateAttention(nn.Module):
    """
    Coordinate Attention 模块
    
    论文: Coordinate Attention for Efficient Mobile Network Design (CVPR 2021)
    优势: 同时编码通道关系和长距离位置依赖，计算开销小
    
    Args:
        in_channels (int): 输入通道数
        reduction (int): 通道压缩比例，默认32
    """
    
    def __init__(self, in_channels, reduction=32):
        super(CoordinateAttention, self).__init__()
        
        self.in_channels = in_channels
        self.reduction = reduction
        
        # 计算中间通道数，至少为8
        mid_channels = max(8, in_channels // reduction)
        
        # X方向全局平均池化 (H方向压缩)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        # Y方向全局平均池化 (W方向压缩)
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        
        # 共享的1x1卷积用于通道压缩和特征融合
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.SiLU(inplace=True)  # SiLU激活函数 (YOLOv8默认)
        
        # 分别生成H和W方向的注意力权重
        self.conv_h = nn.Conv2d(mid_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mid_channels, in_channels, kernel_size=1, stride=1, padding=0)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x (Tensor): 输入特征图 [B, C, H, W]
        
        Returns:
            Tensor: 增强后的特征图 [B, C, H, W]
        """
        identity = x  # 保存输入用于残差连接
        
        batch, channels, height, width = x.size()
        
        # X方向编码: [B, C, H, W] -> [B, C, H, 1]
        x_h = self.pool_h(x)
        # Y方向编码: [B, C, H, W] -> [B, C, 1, W]
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # [B, C, W, 1]
        
        # 拼接X和Y方向特征: [B, C, H+W, 1]
        y = torch.cat([x_h, x_w], dim=2)
        
        # 共享卷积进行特征融合和通道压缩
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        
        # 分离H和W方向特征
        x_h, x_w = torch.split(y, [height, width], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # [B, C, 1, W]
        
        # 生成注意力权重
        a_h = self.conv_h(x_h).sigmoid()  # [B, C, H, 1]
        a_w = self.conv_w(x_w).sigmoid()  # [B, C, 1, W]
        
        # 应用注意力权重
        out = identity * a_h * a_w
        
        return out


class CBAM(nn.Module):
    """
    CBAM (Convolutional Block Attention Module)
    
    论文: CBAM: Convolutional Block Attention Module (ECCV 2018)
    包含通道注意力和空间注意力两个子模块
    
    Args:
        in_channels (int): 输入通道数
        reduction (int): 通道压缩比例
        kernel_size (int): 空间注意力卷积核大小
    """
    
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        
        # 通道注意力模块
        self.channel_attention = ChannelAttention(in_channels, reduction)
        # 空间注意力模块
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x (Tensor): 输入特征图 [B, C, H, W]
        
        Returns:
            Tensor: 增强后的特征图 [B, C, H, W]
        """
        # 先应用通道注意力
        x = self.channel_attention(x) * x
        # 再应用空间注意力
        x = self.spatial_attention(x) * x
        
        return x


class ChannelAttention(nn.Module):
    """
    通道注意力模块
    使用全局平均池化和最大池化聚合空间信息
    """
    
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        
        mid_channels = max(8, in_channels // reduction)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 共享的MLP网络
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """前向传播"""
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return out


class SpatialAttention(nn.Module):
    """
    空间注意力模块
    使用通道维度的平均值和最大值生成空间注意力图
    """
    
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """前向传播"""
        # 在通道维度进行平均和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # 拼接两个特征图
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        
        return self.sigmoid(x)


class AttentionFactory:
    """
    注意力机制工厂类
    用于根据配置选择和创建不同的注意力模块
    """
    
    @staticmethod
    def create_attention(attention_type, in_channels, **kwargs):
        """
        创建注意力模块
        
        Args:
            attention_type (str): 注意力类型 ('ca', 'cbam')
            in_channels (int): 输入通道数
            **kwargs: 其他参数
        
        Returns:
            nn.Module: 注意力模块
        """
        if attention_type.lower() == 'ca':
            reduction = kwargs.get('reduction', 32)
            return CoordinateAttention(in_channels, reduction)
        
        elif attention_type.lower() == 'cbam':
            reduction = kwargs.get('reduction', 16)
            kernel_size = kwargs.get('kernel_size', 7)
            return CBAM(in_channels, reduction, kernel_size)
        
        else:
            raise ValueError(f"Unsupported attention type: {attention_type}")


# 测试代码
if __name__ == '__main__':
    # 测试CoordinateAttention
    print("Testing Coordinate Attention...")
    ca = CoordinateAttention(in_channels=64, reduction=32)
    x = torch.randn(2, 64, 56, 56)  # [B, C, H, W]
    out = ca(x)
    print(f"Input shape: {x.shape}, Output shape: {out.shape}")
    
    # 测试CBAM
    print("\nTesting CBAM...")
    cbam = CBAM(in_channels=128, reduction=16)
    x = torch.randn(2, 128, 28, 28)
    out = cbam(x)
    print(f"Input shape: {x.shape}, Output shape: {out.shape}")
    
    # 测试工厂模式
    print("\nTesting AttentionFactory...")
    att = AttentionFactory.create_attention('ca', 256)
    x = torch.randn(2, 256, 14, 14)
    out = att(x)
    print(f"Factory created CA - Input: {x.shape}, Output: {out.shape}")
    
    print("\n✅ All attention modules tested successfully!")
