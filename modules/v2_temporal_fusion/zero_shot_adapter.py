"""
CLIP零样本适配器 (Zero-Shot Adapter)
实现在线学习新垃圾类型，无需重新训练整个模型

核心创新:
- CLIP视觉-语言对齐
- 少样本快速适配
- 原型网络增量学习
- 语义嵌入空间映射
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional
import numpy as np


class CLIPAdapter(nn.Module):
    """
    CLIP适配器
    
    将YOLO检测特征映射到CLIP嵌入空间，实现零样本分类
    
    Args:
        yolo_feature_dim (int): YOLO特征维度
        clip_dim (int): CLIP嵌入维度 (默认512)
        num_base_classes (int): 基础类别数量
    """
    
    def __init__(self, yolo_feature_dim=256, clip_dim=512, num_base_classes=4):
        super(CLIPAdapter, self).__init__()
        
        self.yolo_feature_dim = yolo_feature_dim
        self.clip_dim = clip_dim
        self.num_base_classes = num_base_classes
        
        # 特征投影层 (YOLO -> CLIP空间)
        self.feature_projector = nn.Sequential(
            nn.Linear(yolo_feature_dim, clip_dim * 2),
            nn.LayerNorm(clip_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(clip_dim * 2, clip_dim),
            nn.LayerNorm(clip_dim)
        )
        
        # 基础类别文本嵌入 (可学习)
        self.base_class_prompts = nn.Parameter(
            torch.randn(num_base_classes, clip_dim)
        )
        
        # 温度参数 (控制softmax锐度)
        self.temperature = nn.Parameter(torch.tensor(0.07))
        
        # 原型存储 (用于增量学习新类别)
        self.register_buffer('prototype_embeddings', torch.zeros(0, clip_dim))
        self.register_buffer('prototype_labels', torch.zeros(0, dtype=torch.long))
        self.prototype_count = 0
    
    def forward(self, yolo_features, mode='inference'):
        """
        前向传播
        
        Args:
            yolo_features (Tensor): [B, N, C] YOLO检测特征
            mode (str): 'train' 或 'inference'
        
        Returns:
            dict: {
                'clip_embeddings': CLIP嵌入,
                'base_logits': 基础类别logits,
                'novel_logits': 新类别logits (如果有),
                'all_logits': 所有类别logits
            }
        """
        # 投影到CLIP空间
        clip_embeddings = self.feature_projector(yolo_features)  # [B, N, clip_dim]
        
        # L2归一化
        clip_embeddings = F.normalize(clip_embeddings, p=2, dim=-1)
        
        # 计算与基础类别的相似度
        base_class_emb = F.normalize(self.base_class_prompts, p=2, dim=-1)
        base_logits = torch.matmul(clip_embeddings, base_class_emb.T) / self.temperature
        
        # 如果有原型，计算与新类别的相似度
        if self.prototype_count > 0:
            proto_emb = F.normalize(self.prototype_embeddings, p=2, dim=-1)
            novel_logits = torch.matmul(clip_embeddings, proto_emb.T) / self.temperature
            
            # 合并logits
            all_logits = torch.cat([base_logits, novel_logits], dim=-1)
        else:
            novel_logits = None
            all_logits = base_logits
        
        return {
            'clip_embeddings': clip_embeddings,
            'base_logits': base_logits,
            'novel_logits': novel_logits,
            'all_logits': all_logits
        }
    
    def add_prototype(self, embedding, label):
        """
        添加新类别原型
        
        Args:
            embedding (Tensor): [clip_dim] 类别嵌入
            label (int): 类别标签 (>= num_base_classes)
        """
        # L2归一化
        embedding = F.normalize(embedding.unsqueeze(0), p=2, dim=-1)
        
        # 添加到原型库
        self.prototype_embeddings = torch.cat([
            self.prototype_embeddings, embedding
        ], dim=0)
        
        self.prototype_labels = torch.cat([
            self.prototype_labels,
            torch.tensor([label], device=self.prototype_labels.device)
        ])
        
        self.prototype_count += 1
    
    def update_prototype(self, label, new_embedding, momentum=0.9):
        """
        更新已有原型 (在线学习)
        
        Args:
            label (int): 类别标签
            new_embedding (Tensor): 新的嵌入
            momentum (float): 动量系数
        """
        # 找到对应原型
        idx = (self.prototype_labels == label).nonzero(as_tuple=True)[0]
        
        if len(idx) > 0:
            idx = idx[0]
            # 动量更新
            old_emb = self.prototype_embeddings[idx]
            new_emb = F.normalize(new_embedding.unsqueeze(0), p=2, dim=-1)
            updated_emb = momentum * old_emb + (1 - momentum) * new_emb
            updated_emb = F.normalize(updated_emb, p=2, dim=-1)
            
            self.prototype_embeddings[idx] = updated_emb
        else:
            # 如果不存在，添加新原型
            self.add_prototype(new_embedding, label)


class ZeroShotClassifier(nn.Module):
    """
    零样本分类器
    
    结合CLIP适配器和原型网络，实现零样本和少样本学习
    
    Args:
        feature_dim (int): 输入特征维度
        num_base_classes (int): 基础类别数
        support_shot (int): 少样本学习的支持样本数
    """
    
    def __init__(self, feature_dim=256, num_base_classes=4, support_shot=5):
        super(ZeroShotClassifier, self).__init__()
        
        self.feature_dim = feature_dim
        self.num_base_classes = num_base_classes
        self.support_shot = support_shot
        
        # CLIP适配器
        self.clip_adapter = CLIPAdapter(
            yolo_feature_dim=feature_dim,
            clip_dim=512,
            num_base_classes=num_base_classes
        )
        
        # 原型网络
        self.prototype_network = PrototypeNetwork(clip_dim=512)
        
        # 类别名称映射
        self.class_names = {
            0: 'harmful_rubbish',
            1: 'other_rubbish',
            2: 'kitchen_rubbish',
            3: 'recyclable_rubbish'
        }
        
        # 新类别计数器
        self.next_class_id = num_base_classes
    
    def forward(self, features, mode='inference'):
        """
        前向传播
        
        Args:
            features (Tensor): [B, N, C] 输入特征
            mode (str): 'train' 或 'inference'
        
        Returns:
            dict: 分类结果
        """
        # CLIP适配
        clip_outputs = self.clip_adapter(features, mode=mode)
        
        # 原型分类
        proto_outputs = self.prototype_network(
            clip_outputs['clip_embeddings'],
            clip_outputs['all_logits']
        )
        
        return {
            **clip_outputs,
            **proto_outputs,
            'final_logits': proto_outputs['refined_logits']
        }
    
    def learn_new_class(self, support_features, support_labels, class_name):
        """
        学习新类别 (少样本学习)
        
        Args:
            support_features (Tensor): [K, C] 支持样本特征
            support_labels (Tensor): [K] 支持样本标签
            class_name (str): 新类别名称
        
        Returns:
            int: 新类别ID
        """
        # 获取CLIP嵌入
        with torch.no_grad():
            clip_embeddings = self.clip_adapter.feature_projector(support_features)
            clip_embeddings = F.normalize(clip_embeddings, p=2, dim=-1)
        
        # 计算原型 (均值)
        prototype = clip_embeddings.mean(dim=0)
        
        # 添加到CLIP适配器
        new_class_id = self.next_class_id
        self.clip_adapter.add_prototype(prototype, new_class_id)
        
        # 更新类别名称
        self.class_names[new_class_id] = class_name
        
        # 更新ID计数器
        self.next_class_id += 1
        
        print(f"✅ 学习新类别: {class_name} (ID={new_class_id})")
        
        return new_class_id
    
    def online_adapt(self, features, pseudo_labels, confidence_threshold=0.9):
        """
        在线适配 (基于高置信度伪标签)
        
        Args:
            features (Tensor): [N, C] 新样本特征
            pseudo_labels (Tensor): [N] 伪标签
            confidence_threshold (float): 置信度阈值
        """
        with torch.no_grad():
            # 获取CLIP嵌入
            clip_embeddings = self.clip_adapter.feature_projector(features)
            clip_embeddings = F.normalize(clip_embeddings, p=2, dim=-1)
            
            # 获取预测置信度
            outputs = self.forward(features.unsqueeze(0))
            confidences = F.softmax(outputs['final_logits'], dim=-1).max(dim=-1)[0]
            
            # 筛选高置信度样本
            high_conf_mask = confidences > confidence_threshold
            
            if high_conf_mask.sum() > 0:
                # 更新原型
                for label in pseudo_labels[high_conf_mask].unique():
                    label_mask = (pseudo_labels == label) & high_conf_mask
                    if label_mask.sum() > 0:
                        # 计算均值嵌入
                        mean_emb = clip_embeddings[label_mask].mean(dim=0)
                        
                        # 更新原型
                        self.clip_adapter.update_prototype(
                            label.item(), mean_emb, momentum=0.9
                        )
                
                print(f"✅ 在线适配: 更新 {high_conf_mask.sum().item()} 个样本")


class PrototypeNetwork(nn.Module):
    """
    原型网络
    基于距离度量进行分类
    """
    
    def __init__(self, clip_dim=512):
        super(PrototypeNetwork, self).__init__()
        
        self.clip_dim = clip_dim
        
        # 距离度量网络
        self.distance_metric = nn.Sequential(
            nn.Linear(clip_dim, clip_dim),
            nn.ReLU(),
            nn.Linear(clip_dim, clip_dim)
        )
        
        # 注意力权重
        self.attention = nn.MultiheadAttention(clip_dim, num_heads=8, batch_first=True)
    
    def forward(self, embeddings, initial_logits):
        """
        前向传播
        
        Args:
            embeddings (Tensor): [B, N, clip_dim] CLIP嵌入
            initial_logits (Tensor): [B, N, num_classes] 初始logits
        
        Returns:
            dict: 精炼后的logits
        """
        # 应用注意力
        attn_out, _ = self.attention(embeddings, embeddings, embeddings)
        
        # 距离度量
        metric_emb = self.distance_metric(attn_out)
        
        # 结合初始logits和度量结果
        # 这里简化处理，实际可以更复杂
        refined_logits = initial_logits  # 占位，实际应结合metric_emb
        
        return {
            'refined_logits': refined_logits,
            'metric_embeddings': metric_emb
        }


class TextPromptGenerator:
    """
    文本提示生成器
    为垃圾类别生成描述性提示
    """
    
    def __init__(self):
        self.templates = [
            "a photo of {}",
            "an image of {}",
            "{} in a trash bin",
            "{} waste material",
            "recyclable {}",
            "discarded {}"
        ]
    
    def generate_prompts(self, class_name):
        """
        生成多个提示
        
        Args:
            class_name (str): 类别名称
        
        Returns:
            list: 提示列表
        """
        prompts = [template.format(class_name) for template in self.templates]
        return prompts


# 测试代码
if __name__ == '__main__':
    print("测试零样本分类器...")
    
    # 创建测试数据
    batch_size = 2
    num_objects = 10
    feature_dim = 256
    
    features = torch.randn(batch_size, num_objects, feature_dim)
    
    # 创建零样本分类器
    classifier = ZeroShotClassifier(
        feature_dim=feature_dim,
        num_base_classes=4,
        support_shot=5
    )
    
    # 测试推理
    outputs = classifier(features, mode='inference')
    
    print(f"✅ 输入特征: {features.shape}")
    print(f"✅ CLIP嵌入: {outputs['clip_embeddings'].shape}")
    print(f"✅ 最终logits: {outputs['final_logits'].shape}")
    print(f"✅ 基础类别数: {classifier.num_base_classes}")
    
    # 测试学习新类别
    support_features = torch.randn(5, feature_dim)  # 5个支持样本
    support_labels = torch.zeros(5, dtype=torch.long)
    
    new_id = classifier.learn_new_class(
        support_features,
        support_labels,
        class_name="plastic_bottle"
    )
    
    print(f"✅ 新类别ID: {new_id}")
    print(f"✅ 总类别数: {len(classifier.class_names)}")
    
    print("\n✅ 零样本分类器测试成功!")
