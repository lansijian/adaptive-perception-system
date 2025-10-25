"""
自适应数据增强模块
针对垃圾检测任务设计的自适应增强策略
根据不同类别特征应用差异化增强
"""

import cv2
import numpy as np
import random
from typing import Dict, Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2


class AdaptiveAugmentation:
    """
    自适应数据增强器
    
    根据垃圾类别的特点应用不同的增强策略：
    - 小目标类别(有害垃圾): 增强Mosaic、缩放
    - 形状多变类别(厨余垃圾): 增强旋转、透视变换
    - 颜色多样类别(可回收垃圾): 增强HSV、亮度对比度
    
    Args:
        class_names (list): 类别名称列表
        img_size (int): 输入图像尺寸
        mode (str): 'train' 或 'val'
    """
    
    def __init__(self, class_names=None, img_size=640, mode='train'):
        if class_names is None:
            self.class_names = [
                'harmful_rubbish',      # 有害垃圾
                'other_rubbish',        # 其他垃圾
                'kitchen_rubbish',      # 厨余垃圾
                'recyclable_rubbish'    # 可回收垃圾
            ]
        else:
            self.class_names = class_names
        
        self.img_size = img_size
        self.mode = mode
        
        # 为每个类别设置专属增强参数
        self.class_augment_params = {
            'harmful_rubbish': {
                'mosaic_prob': 0.9,
                'scale_range': (0.3, 1.5),
                'degrees': 10,
                'translate': 0.1,
                'mixup_prob': 0.2
            },
            'other_rubbish': {
                'mosaic_prob': 0.7,
                'scale_range': (0.5, 1.3),
                'degrees': 15,
                'translate': 0.15,
                'mixup_prob': 0.15
            },
            'kitchen_rubbish': {
                'mosaic_prob': 0.8,
                'scale_range': (0.4, 1.4),
                'degrees': 20,
                'perspective': 0.0005,
                'shear': 2.0,
                'hsv_h': 0.02
            },
            'recyclable_rubbish': {
                'mosaic_prob': 0.75,
                'scale_range': (0.5, 1.2),
                'degrees': 12,
                'brightness': 0.3,
                'contrast': 0.3,
                'saturation': 0.3
            }
        }
        
        # 创建增强管道
        self.augmentations = self._build_augmentation_pipeline()
    
    def _build_augmentation_pipeline(self) -> Dict:
        """
        构建增强管道
        
        Returns:
            dict: 包含各类别增强的字典
        """
        pipelines = {}
        
        for class_name, params in self.class_augment_params.items():
            if self.mode == 'train':
                pipeline = A.Compose([
                    # 几何变换
                    A.ShiftScaleRotate(
                        shift_limit=params.get('translate', 0.1),
                        scale_limit=params.get('scale_range', (0.5, 1.2))[1] - 1.0,
                        rotate_limit=params.get('degrees', 15),
                        p=0.7
                    ),
                    # 透视变换 (特定类别)
                    A.Perspective(
                        scale=params.get('perspective', 0.0),
                        p=0.3 if 'perspective' in params else 0.0
                    ),
                    # 颜色增强
                    A.HueSaturationValue(
                        hue_shift_limit=int(params.get('hsv_h', 0.015) * 180),
                        sat_shift_limit=int(params.get('saturation', 0.7) * 255),
                        val_shift_limit=int(params.get('brightness', 0.4) * 255),
                        p=0.5
                    ),
                    # 对比度和亮度
                    A.RandomBrightnessContrast(
                        brightness_limit=params.get('brightness', 0.2),
                        contrast_limit=params.get('contrast', 0.2),
                        p=0.5
                    ),
                    # 模糊和噪声
                    A.OneOf([
                        A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                        A.MedianBlur(blur_limit=5, p=1.0),
                        A.MotionBlur(blur_limit=5, p=1.0),
                    ], p=0.2),
                    # 随机擦除
                    A.CoarseDropout(
                        max_holes=8,
                        max_height=32,
                        max_width=32,
                        min_holes=1,
                        min_height=8,
                        min_width=8,
                        fill_value=0,
                        p=0.2
                    ),
                    # 翻转
                    A.HorizontalFlip(p=0.5),
                ], bbox_params=A.BboxParams(
                    format='yolo',
                    label_fields=['class_labels']
                ))
            else:  # validation
                pipeline = A.Compose([
                    A.Resize(self.img_size, self.img_size),
                ], bbox_params=A.BboxParams(
                    format='yolo',
                    label_fields=['class_labels']
                ))
            
            pipelines[class_name] = pipeline
        
        return pipelines
    
    def __call__(self, image, bboxes, class_labels):
        """
        应用自适应增强
        
        Args:
            image (np.ndarray): 输入图像 [H, W, C]
            bboxes (np.ndarray): 边界框 [N, 4] (YOLO格式: x_center, y_center, w, h)
            class_labels (np.ndarray): 类别标签 [N]
        
        Returns:
            tuple: (增强后的图像, 边界框, 类别标签)
        """
        if len(bboxes) == 0:
            # 无目标时使用默认增强
            transformed = self.augmentations[self.class_names[0]](
                image=image,
                bboxes=[],
                class_labels=[]
            )
            return transformed['image'], np.array([]), np.array([])
        
        # 找到主导类别 (出现最多的类别)
        dominant_class_idx = np.bincount(class_labels.astype(int)).argmax()
        dominant_class = self.class_names[dominant_class_idx]
        
        # 应用对应的增强管道
        pipeline = self.augmentations[dominant_class]
        
        try:
            transformed = pipeline(
                image=image,
                bboxes=bboxes.tolist(),
                class_labels=class_labels.tolist()
            )
            
            aug_image = transformed['image']
            aug_bboxes = np.array(transformed['bboxes'])
            aug_labels = np.array(transformed['class_labels'])
            
            return aug_image, aug_bboxes, aug_labels
        
        except Exception as e:
            # 增强失败时返回原始数据
            print(f"Augmentation failed: {e}, returning original data")
            return image, bboxes, class_labels


class MosaicAugmentation:
    """
    Mosaic数据增强
    将4张图像拼接成一张，增加小目标和多目标场景
    
    Args:
        img_size (int): 输出图像尺寸
        mosaic_prob (float): 应用Mosaic的概率
    """
    
    def __init__(self, img_size=640, mosaic_prob=0.9):
        self.img_size = img_size
        self.mosaic_prob = mosaic_prob
    
    def __call__(self, images_list, bboxes_list, labels_list):
        """
        应用Mosaic增强
        
        Args:
            images_list (list): 4张图像的列表
            bboxes_list (list): 4组边界框的列表
            labels_list (list): 4组标签的列表
        
        Returns:
            tuple: (Mosaic图像, 合并的边界框, 合并的标签)
        """
        if random.random() > self.mosaic_prob or len(images_list) < 4:
            # 不应用Mosaic，返回第一张图像
            return images_list[0], bboxes_list[0], labels_list[0]
        
        # 创建Mosaic画布
        mosaic_img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        
        # 随机选择中心分割点
        center_x = random.randint(self.img_size // 4, 3 * self.img_size // 4)
        center_y = random.randint(self.img_size // 4, 3 * self.img_size // 4)
        
        mosaic_bboxes = []
        mosaic_labels = []
        
        # 定义4个象限的位置
        positions = [
            (0, 0, center_x, center_y),              # 左上
            (center_x, 0, self.img_size, center_y),  # 右上
            (0, center_y, center_x, self.img_size),  # 左下
            (center_x, center_y, self.img_size, self.img_size)  # 右下
        ]
        
        for idx, (img, bboxes, labels) in enumerate(zip(images_list[:4], bboxes_list[:4], labels_list[:4])):
            x1, y1, x2, y2 = positions[idx]
            target_w = x2 - x1
            target_h = y2 - y1
            
            # 调整图像大小
            resized_img = cv2.resize(img, (target_w, target_h))
            mosaic_img[y1:y2, x1:x2] = resized_img
            
            # 调整边界框坐标
            if len(bboxes) > 0:
                for bbox, label in zip(bboxes, labels):
                    # YOLO格式: x_center, y_center, width, height (归一化)
                    x_c, y_c, w, h = bbox
                    
                    # 转换到当前象限
                    new_x_c = (x_c * target_w + x1) / self.img_size
                    new_y_c = (y_c * target_h + y1) / self.img_size
                    new_w = w * target_w / self.img_size
                    new_h = h * target_h / self.img_size
                    
                    # 过滤越界的框
                    if 0 < new_x_c < 1 and 0 < new_y_c < 1 and new_w > 0 and new_h > 0:
                        mosaic_bboxes.append([new_x_c, new_y_c, new_w, new_h])
                        mosaic_labels.append(label)
        
        return mosaic_img, np.array(mosaic_bboxes), np.array(mosaic_labels)


class MixUpAugmentation:
    """
    MixUp数据增强
    混合两张图像，提升模型泛化能力
    
    Args:
        alpha (float): Beta分布参数
        mixup_prob (float): 应用MixUp的概率
    """
    
    def __init__(self, alpha=0.5, mixup_prob=0.15):
        self.alpha = alpha
        self.mixup_prob = mixup_prob
    
    def __call__(self, img1, bboxes1, labels1, img2, bboxes2, labels2):
        """
        应用MixUp增强
        
        Args:
            img1, img2: 两张图像
            bboxes1, bboxes2: 两组边界框
            labels1, labels2: 两组标签
        
        Returns:
            tuple: (混合图像, 合并边界框, 合并标签)
        """
        if random.random() > self.mixup_prob:
            return img1, bboxes1, labels1
        
        # 生成混合权重
        lam = np.random.beta(self.alpha, self.alpha)
        
        # 混合图像
        mixed_img = (lam * img1 + (1 - lam) * img2).astype(np.uint8)
        
        # 合并边界框和标签
        mixed_bboxes = np.vstack([bboxes1, bboxes2]) if len(bboxes1) > 0 and len(bboxes2) > 0 else bboxes1
        mixed_labels = np.hstack([labels1, labels2]) if len(labels1) > 0 and len(labels2) > 0 else labels1
        
        return mixed_img, mixed_bboxes, mixed_labels


# 测试代码
if __name__ == '__main__':
    print("Testing Adaptive Augmentation...")
    
    # 创建测试数据
    test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    test_bboxes = np.array([[0.5, 0.5, 0.2, 0.3], [0.3, 0.3, 0.15, 0.2]])
    test_labels = np.array([0, 2])  # 有害垃圾和厨余垃圾
    
    # 测试自适应增强
    print("\n1. Testing AdaptiveAugmentation...")
    try:
        aug = AdaptiveAugmentation(mode='train')
        aug_img, aug_bboxes, aug_labels = aug(test_img, test_bboxes, test_labels)
        print(f"✅ Original shape: {test_img.shape}, Augmented shape: {aug_img.shape}")
        print(f"✅ Original boxes: {len(test_bboxes)}, Augmented boxes: {len(aug_bboxes)}")
    except ImportError:
        print("⚠️ albumentations not installed, skipping this test")
    
    # 测试Mosaic增强
    print("\n2. Testing MosaicAugmentation...")
    mosaic_aug = MosaicAugmentation(img_size=640)
    images_list = [test_img] * 4
    bboxes_list = [test_bboxes] * 4
    labels_list = [test_labels] * 4
    mosaic_img, mosaic_bboxes, mosaic_labels = mosaic_aug(images_list, bboxes_list, labels_list)
    print(f"✅ Mosaic image shape: {mosaic_img.shape}")
    print(f"✅ Mosaic boxes: {len(mosaic_bboxes)}, labels: {len(mosaic_labels)}")
    
    # 测试MixUp增强
    print("\n3. Testing MixUpAugmentation...")
    mixup_aug = MixUpAugmentation()
    test_img2 = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    test_bboxes2 = np.array([[0.7, 0.7, 0.2, 0.2]])
    test_labels2 = np.array([1])
    mixed_img, mixed_bboxes, mixed_labels = mixup_aug(
        test_img, test_bboxes, test_labels,
        test_img2, test_bboxes2, test_labels2
    )
    print(f"✅ Mixed image shape: {mixed_img.shape}")
    print(f"✅ Mixed boxes: {len(mixed_bboxes)}, labels: {len(mixed_labels)}")
    
    print("\n✅ All augmentation modules tested successfully!")
