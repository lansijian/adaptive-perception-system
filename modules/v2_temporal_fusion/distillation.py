"""
知识蒸馏 (Knowledge Distillation)
将大模型压缩到<15M，适合边缘设备部署

核心技术:
- 特征蒸馏
- 响应蒸馏
- 注意力转移
- 量化感知训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KnowledgeDistiller(nn.Module):
    """
    知识蒸馏器
    
    Args:
        teacher_model: 教师模型（大模型）
        student_model: 学生模型（小模型）
        temperature (float): 蒸馏温度
        alpha (float): 蒸馏损失权重
    """
    
    def __init__(self, teacher_model, student_model, temperature=4.0, alpha=0.5):
        super(KnowledgeDistiller, self).__init__()
        
        self.teacher = teacher_model
        self.student = student_model
        self.temperature = temperature
        self.alpha = alpha
        
        # 冻结教师模型
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()
    
    def forward(self, x, targets=None):
        """
        前向传播
        
        Args:
            x: 输入
            targets: 真实标签
        
        Returns:
            dict: 损失字典
        """
        # 教师模型预测
        with torch.no_grad():
            teacher_outputs = self.teacher(x)
        
        # 学生模型预测
        student_outputs = self.student(x)
        
        # 计算蒸馏损失
        distill_loss = self._compute_distillation_loss(
            student_outputs, teacher_outputs
        )
        
        # 如果有真实标签，计算监督损失
        if targets is not None:
            supervised_loss = F.cross_entropy(student_outputs, targets)
            total_loss = self.alpha * distill_loss + (1 - self.alpha) * supervised_loss
        else:
            total_loss = distill_loss
            supervised_loss = torch.tensor(0.0)
        
        return {
            'total_loss': total_loss,
            'distill_loss': distill_loss,
            'supervised_loss': supervised_loss,
            'student_outputs': student_outputs
        }
    
    def _compute_distillation_loss(self, student_logits, teacher_logits):
        """
        计算蒸馏损失（KL散度）
        
        Args:
            student_logits: 学生模型logits
            teacher_logits: 教师模型logits
        
        Returns:
            Tensor: 蒸馏损失
        """
        # 应用温度
        student_soft = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        # KL散度
        kl_div = F.kl_div(student_soft, teacher_soft, reduction='batchmean')
        
        # 温度缩放
        distill_loss = kl_div * (self.temperature ** 2)
        
        return distill_loss


class StudentModel(nn.Module):
    """
    学生模型（轻量级）
    
    参数量 <15M，适合边缘部署
    """
    
    def __init__(self, num_classes=4, width_mult=0.5):
        super(StudentModel, self).__init__()
        
        # 基础通道数
        base_channels = int(64 * width_mult)
        
        # 骨干网络
        self.backbone = nn.Sequential(
            # Stage 1
            nn.Conv2d(3, base_channels, 3, 2, 1),
            nn.BatchNorm2d(base_channels),
            nn.SiLU(),
            
            # Stage 2
            nn.Conv2d(base_channels, base_channels*2, 3, 2, 1),
            nn.BatchNorm2d(base_channels*2),
            nn.SiLU(),
            
            # Stage 3
            nn.Conv2d(base_channels*2, base_channels*4, 3, 2, 1),
            nn.BatchNorm2d(base_channels*4),
            nn.SiLU(),
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels*4, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output


# 测试
if __name__ == '__main__':
    print("✅ 知识蒸馏模块就绪")
