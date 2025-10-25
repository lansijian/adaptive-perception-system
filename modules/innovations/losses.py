"""
改进的损失函数模块
实现Focal Loss等优化损失，解决类别不平衡问题
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss 实现
    
    论文: Focal Loss for Dense Object Detection (ICCV 2017)
    用于解决类别不平衡问题，降低简单样本权重，聚焦困难样本
    
    公式: FL(pt) = -α(1-pt)^γ * log(pt)
    
    Args:
        alpha (float or list): 类别权重系数
        gamma (float): 聚焦参数，增大gamma会更聚焦困难样本
        reduction (str): 损失聚合方式 ('none', 'mean', 'sum')
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        前向传播计算Focal Loss
        
        Args:
            inputs (Tensor): 模型预测值 [N, C] (logits)
            targets (Tensor): 真实标签 [N]
        
        Returns:
            Tensor: Focal loss值
        """
        # 计算交叉熵损失 (未归一化)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # 获取预测概率
        pt = torch.exp(-ce_loss)  # pt = exp(-CE) = p(正确类别)
        
        # 计算Focal Loss
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        # 应用reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class MultiClassFocalLoss(nn.Module):
    """
    多类别Focal Loss
    支持为每个类别设置不同的alpha权重
    
    Args:
        alpha (list): 每个类别的权重 [num_classes]
        gamma (float): 聚焦参数
        num_classes (int): 类别数量
    """
    
    def __init__(self, alpha=None, gamma=2.0, num_classes=4):
        super(MultiClassFocalLoss, self).__init__()
        self.gamma = gamma
        self.num_classes = num_classes
        
        # 设置类别权重
        if alpha is None:
            self.alpha = torch.ones(num_classes)
        else:
            if isinstance(alpha, list):
                self.alpha = torch.tensor(alpha)
            else:
                self.alpha = alpha
    
    def forward(self, inputs, targets):
        """
        前向传播
        
        Args:
            inputs (Tensor): 预测值 [N, C]
            targets (Tensor): 真实标签 [N]
        
        Returns:
            Tensor: 损失值
        """
        # 将alpha移到相同设备
        if self.alpha.device != inputs.device:
            self.alpha = self.alpha.to(inputs.device)
        
        # 计算softmax概率
        p = F.softmax(inputs, dim=1)
        
        # one-hot编码
        targets_one_hot = F.one_hot(targets, self.num_classes).float()
        
        # 获取正确类别的概率
        pt = (p * targets_one_hot).sum(dim=1)
        
        # 获取每个样本的alpha值
        alpha_t = (self.alpha * targets_one_hot).sum(dim=1)
        
        # 计算Focal Loss
        focal_loss = -alpha_t * (1 - pt) ** self.gamma * torch.log(pt + 1e-8)
        
        return focal_loss.mean()


class ImprovedLoss(nn.Module):
    """
    改进的综合损失函数
    结合边界框损失、分类损失(Focal)、DFL损失
    
    用于垃圾检测任务的损失函数组合
    
    Args:
        box_weight (float): 边界框损失权重
        cls_weight (float): 分类损失权重
        dfl_weight (float): DFL损失权重
        focal_gamma (float): Focal Loss gamma参数
        class_weights (list): 各类别权重
    """
    
    def __init__(self, 
                 box_weight=7.5,
                 cls_weight=0.5,
                 dfl_weight=1.5,
                 focal_gamma=2.0,
                 class_weights=None):
        super(ImprovedLoss, self).__init__()
        
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.dfl_weight = dfl_weight
        
        # 分类损失使用Focal Loss
        self.focal_loss = MultiClassFocalLoss(
            alpha=class_weights,
            gamma=focal_gamma,
            num_classes=4  # 垃圾分类4个类别
        )
    
    def forward(self, predictions, targets):
        """
        前向传播计算总损失
        
        Args:
            predictions (dict): 包含各类预测值的字典
            targets (dict): 包含真实标签的字典
        
        Returns:
            dict: 包含各项损失值的字典
        """
        losses = {}
        
        # 边界框损失 (这里使用简化示例，实际应与YOLOv8集成)
        if 'box' in predictions and 'box' in targets:
            box_loss = F.smooth_l1_loss(predictions['box'], targets['box'])
            losses['box_loss'] = box_loss * self.box_weight
        
        # 分类损失 (使用Focal Loss)
        if 'cls' in predictions and 'cls' in targets:
            cls_loss = self.focal_loss(predictions['cls'], targets['cls'])
            losses['cls_loss'] = cls_loss * self.cls_weight
        
        # DFL损失
        if 'dfl' in predictions and 'dfl' in targets:
            dfl_loss = F.cross_entropy(predictions['dfl'], targets['dfl'])
            losses['dfl_loss'] = dfl_loss * self.dfl_weight
        
        # 总损失
        losses['total_loss'] = sum(losses.values())
        
        return losses


class OHEMLoss(nn.Module):
    """
    在线困难样本挖掘损失 (Online Hard Example Mining)
    
    选择损失最大的样本进行训练，忽略简单样本
    
    Args:
        ratio (float): 困难样本比例 (0~1)
        base_loss (nn.Module): 基础损失函数
    """
    
    def __init__(self, ratio=0.7, base_loss=None):
        super(OHEMLoss, self).__init__()
        self.ratio = ratio
        self.base_loss = base_loss if base_loss else nn.CrossEntropyLoss(reduction='none')
    
    def forward(self, inputs, targets):
        """
        前向传播
        
        Args:
            inputs (Tensor): 预测值 [N, C]
            targets (Tensor): 真实标签 [N]
        
        Returns:
            Tensor: OHEM损失
        """
        # 计算每个样本的损失
        batch_size = inputs.size(0)
        losses = self.base_loss(inputs, targets)
        
        # 选择困难样本数量
        num_hard = int(batch_size * self.ratio)
        
        # 按损失大小排序，选择top-k困难样本
        sorted_losses, _ = torch.sort(losses, descending=True)
        keep_losses = sorted_losses[:num_hard]
        
        return keep_losses.mean()


class BalancedBCELoss(nn.Module):
    """
    平衡的二元交叉熵损失
    用于处理正负样本不平衡
    
    Args:
        pos_weight (float): 正样本权重
        neg_weight (float): 负样本权重
    """
    
    def __init__(self, pos_weight=1.0, neg_weight=1.0):
        super(BalancedBCELoss, self).__init__()
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight
    
    def forward(self, inputs, targets):
        """
        前向传播
        
        Args:
            inputs (Tensor): 预测值 [N]
            targets (Tensor): 真实标签 [N] (0或1)
        
        Returns:
            Tensor: 损失值
        """
        # 计算BCE损失
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # 应用权重
        weights = targets * self.pos_weight + (1 - targets) * self.neg_weight
        weighted_loss = bce_loss * weights
        
        return weighted_loss.mean()


class LossFactory:
    """
    损失函数工厂类
    用于创建不同的损失函数
    """
    
    @staticmethod
    def create_loss(loss_type, **kwargs):
        """
        创建损失函数
        
        Args:
            loss_type (str): 损失类型
            **kwargs: 损失函数参数
        
        Returns:
            nn.Module: 损失函数模块
        """
        if loss_type == 'focal':
            return FocalLoss(**kwargs)
        
        elif loss_type == 'multi_focal':
            return MultiClassFocalLoss(**kwargs)
        
        elif loss_type == 'improved':
            return ImprovedLoss(**kwargs)
        
        elif loss_type == 'ohem':
            return OHEMLoss(**kwargs)
        
        elif loss_type == 'balanced_bce':
            return BalancedBCELoss(**kwargs)
        
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")


# 测试代码
if __name__ == '__main__':
    print("Testing Loss Functions...")
    
    # 测试Focal Loss
    print("\n1. Testing Focal Loss...")
    focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
    inputs = torch.randn(32, 4)  # [batch_size, num_classes]
    targets = torch.randint(0, 4, (32,))  # [batch_size]
    loss = focal_loss(inputs, targets)
    print(f"Focal Loss: {loss.item():.4f}")
    
    # 测试多类别Focal Loss
    print("\n2. Testing Multi-Class Focal Loss...")
    class_weights = [0.8, 1.2, 1.0, 0.9]  # 垃圾分类4类权重
    multi_focal = MultiClassFocalLoss(alpha=class_weights, gamma=2.0, num_classes=4)
    loss = multi_focal(inputs, targets)
    print(f"Multi-Class Focal Loss: {loss.item():.4f}")
    
    # 测试OHEM Loss
    print("\n3. Testing OHEM Loss...")
    ohem_loss = OHEMLoss(ratio=0.7)
    loss = ohem_loss(inputs, targets)
    print(f"OHEM Loss: {loss.item():.4f}")
    
    # 测试损失工厂
    print("\n4. Testing Loss Factory...")
    loss_fn = LossFactory.create_loss('focal', alpha=0.25, gamma=2.0)
    loss = loss_fn(inputs, targets)
    print(f"Factory created Focal Loss: {loss.item():.4f}")
    
    print("\n✅ All loss functions tested successfully!")
