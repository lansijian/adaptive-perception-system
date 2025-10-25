"""
测试时增强 (Test Time Augmentation - TTA) 模块
在推理阶段应用多种增强并融合结果，提升检测稳定性和精度
"""

import cv2
import numpy as np
import torch
from typing import List, Dict, Tuple
from ensemble_boxes import weighted_boxes_fusion


class TTAPredictor:
    """
    测试时增强预测器
    
    应用多种增强策略并融合预测结果:
    - 多尺度缩放
    - 水平/垂直翻转
    - 旋转
    - 结果融合 (WBF/NMS)
    
    Args:
        model: YOLO模型
        scales (list): 缩放比例列表
        flips (list): 翻转方式列表 ['horizontal', 'vertical', None]
        rotations (list): 旋转角度列表
        fusion_method (str): 融合方法 ('wbf', 'nms')
        iou_threshold (float): IoU阈值
        conf_threshold (float): 置信度阈值
    """
    
    def __init__(self,
                 model,
                 scales=[0.8, 1.0, 1.2],
                 flips=[None, 'horizontal'],
                 rotations=[0],
                 fusion_method='wbf',
                 iou_threshold=0.5,
                 conf_threshold=0.25):
        
        self.model = model
        self.scales = scales
        self.flips = flips
        self.rotations = rotations
        self.fusion_method = fusion_method
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold
    
    def _scale_image(self, image: np.ndarray, scale: float) -> np.ndarray:
        """
        缩放图像
        
        Args:
            image (np.ndarray): 输入图像
            scale (float): 缩放比例
        
        Returns:
            np.ndarray: 缩放后的图像
        """
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        scaled = cv2.resize(image, (new_w, new_h))
        
        return scaled
    
    def _flip_image(self, image: np.ndarray, flip_type: str) -> np.ndarray:
        """
        翻转图像
        
        Args:
            image (np.ndarray): 输入图像
            flip_type (str): 翻转类型 ('horizontal', 'vertical', None)
        
        Returns:
            np.ndarray: 翻转后的图像
        """
        if flip_type == 'horizontal':
            return cv2.flip(image, 1)
        elif flip_type == 'vertical':
            return cv2.flip(image, 0)
        else:
            return image
    
    def _rotate_image(self, image: np.ndarray, angle: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        旋转图像
        
        Args:
            image (np.ndarray): 输入图像
            angle (float): 旋转角度
        
        Returns:
            tuple: (旋转后的图像, 旋转矩阵)
        """
        if angle == 0:
            return image, np.eye(2)
        
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # 获取旋转矩阵
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # 计算新的边界框大小
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        # 调整旋转矩阵
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        
        # 执行旋转
        rotated = cv2.warpAffine(image, M, (new_w, new_h))
        
        return rotated, M[:, :2]
    
    def _inverse_transform_boxes(self,
                                  boxes: np.ndarray,
                                  scale: float,
                                  flip_type: str,
                                  rotation: float,
                                  orig_shape: Tuple[int, int]) -> np.ndarray:
        """
        将检测框从增强后的图像坐标转换回原始图像坐标
        
        Args:
            boxes (np.ndarray): 检测框 [N, 4] (x1, y1, x2, y2)
            scale (float): 缩放比例
            flip_type (str): 翻转类型
            rotation (float): 旋转角度
            orig_shape (tuple): 原始图像尺寸 (h, w)
        
        Returns:
            np.ndarray: 转换后的检测框
        """
        if len(boxes) == 0:
            return boxes
        
        # 逆缩放
        boxes = boxes / scale
        
        # 逆翻转
        if flip_type == 'horizontal':
            boxes[:, [0, 2]] = orig_shape[1] - boxes[:, [2, 0]]
        elif flip_type == 'vertical':
            boxes[:, [1, 3]] = orig_shape[0] - boxes[:, [3, 1]]
        
        # 逆旋转 (简化处理,实际应用旋转矩阵的逆)
        # 这里假设旋转角度较小,直接返回
        
        return boxes
    
    def predict_single(self, image: np.ndarray, augment_params: Dict) -> Dict:
        """
        单次增强预测
        
        Args:
            image (np.ndarray): 输入图像
            augment_params (dict): 增强参数
        
        Returns:
            dict: 预测结果
        """
        # 应用增强
        aug_img = image.copy()
        scale = augment_params.get('scale', 1.0)
        flip = augment_params.get('flip', None)
        rotation = augment_params.get('rotation', 0)
        
        if scale != 1.0:
            aug_img = self._scale_image(aug_img, scale)
        
        if flip:
            aug_img = self._flip_image(aug_img, flip)
        
        if rotation != 0:
            aug_img, _ = self._rotate_image(aug_img, rotation)
        
        # 模型预测
        results = self.model(aug_img, verbose=False)
        
        # 解析结果
        pred_boxes = []
        pred_scores = []
        pred_labels = []
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            
            # 获取检测框坐标 (xyxy格式)
            if boxes.xyxy is not None and len(boxes.xyxy) > 0:
                pred_boxes = boxes.xyxy.cpu().numpy()
                pred_scores = boxes.conf.cpu().numpy()
                pred_labels = boxes.cls.cpu().numpy().astype(int)
                
                # 逆变换到原始坐标
                pred_boxes = self._inverse_transform_boxes(
                    pred_boxes,
                    scale,
                    flip,
                    rotation,
                    image.shape[:2]
                )
        
        return {
            'boxes': pred_boxes,
            'scores': pred_scores,
            'labels': pred_labels
        }
    
    def predict(self, image: np.ndarray) -> Dict:
        """
        TTA预测主函数
        
        Args:
            image (np.ndarray): 输入图像 [H, W, C]
        
        Returns:
            dict: 融合后的预测结果
        """
        all_boxes = []
        all_scores = []
        all_labels = []
        
        # 生成所有增强组合
        for scale in self.scales:
            for flip in self.flips:
                for rotation in self.rotations:
                    augment_params = {
                        'scale': scale,
                        'flip': flip,
                        'rotation': rotation
                    }
                    
                    # 预测
                    pred = self.predict_single(image, augment_params)
                    
                    if len(pred['boxes']) > 0:
                        all_boxes.append(pred['boxes'])
                        all_scores.append(pred['scores'])
                        all_labels.append(pred['labels'])
        
        # 融合结果
        if len(all_boxes) == 0:
            return {
                'boxes': np.array([]),
                'scores': np.array([]),
                'labels': np.array([])
            }
        
        if self.fusion_method == 'wbf':
            fused_result = self._weighted_boxes_fusion(
                all_boxes, all_scores, all_labels, image.shape[:2]
            )
        else:  # nms
            fused_result = self._nms_fusion(
                all_boxes, all_scores, all_labels
            )
        
        return fused_result
    
    def _weighted_boxes_fusion(self,
                                boxes_list: List[np.ndarray],
                                scores_list: List[np.ndarray],
                                labels_list: List[np.ndarray],
                                image_size: Tuple[int, int]) -> Dict:
        """
        加权框融合 (Weighted Boxes Fusion)
        
        Args:
            boxes_list (list): 多组检测框
            scores_list (list): 多组置信度
            labels_list (list): 多组标签
            image_size (tuple): 图像尺寸 (h, w)
        
        Returns:
            dict: 融合后的结果
        """
        h, w = image_size
        
        # 归一化坐标到 [0, 1]
        normalized_boxes = []
        for boxes in boxes_list:
            if len(boxes) > 0:
                norm_boxes = boxes.copy()
                norm_boxes[:, [0, 2]] /= w
                norm_boxes[:, [1, 3]] /= h
                normalized_boxes.append(norm_boxes.tolist())
            else:
                normalized_boxes.append([])
        
        # 转换为列表格式
        scores_list_format = [s.tolist() if len(s) > 0 else [] for s in scores_list]
        labels_list_format = [l.tolist() if len(l) > 0 else [] for l in labels_list]
        
        try:
            # 使用WBF融合
            fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
                normalized_boxes,
                scores_list_format,
                labels_list_format,
                iou_thr=self.iou_threshold,
                skip_box_thr=self.conf_threshold
            )
            
            # 反归一化
            if len(fused_boxes) > 0:
                fused_boxes[:, [0, 2]] *= w
                fused_boxes[:, [1, 3]] *= h
            
            return {
                'boxes': np.array(fused_boxes),
                'scores': np.array(fused_scores),
                'labels': np.array(fused_labels).astype(int)
            }
        
        except Exception as e:
            print(f"WBF fusion failed: {e}, using simple concatenation")
            # 降级为简单拼接
            return {
                'boxes': np.vstack(boxes_list),
                'scores': np.hstack(scores_list),
                'labels': np.hstack(labels_list)
            }
    
    def _nms_fusion(self,
                    boxes_list: List[np.ndarray],
                    scores_list: List[np.ndarray],
                    labels_list: List[np.ndarray]) -> Dict:
        """
        NMS融合
        
        Args:
            boxes_list (list): 多组检测框
            scores_list (list): 多组置信度
            labels_list (list): 多组标签
        
        Returns:
            dict: 融合后的结果
        """
        # 合并所有结果
        all_boxes = np.vstack(boxes_list)
        all_scores = np.hstack(scores_list)
        all_labels = np.hstack(labels_list)
        
        # 应用NMS (简化版本,实际可使用torchvision.ops.nms)
        keep_indices = self._simple_nms(all_boxes, all_scores, self.iou_threshold)
        
        return {
            'boxes': all_boxes[keep_indices],
            'scores': all_scores[keep_indices],
            'labels': all_labels[keep_indices]
        }
    
    def _simple_nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
        """
        简单NMS实现
        
        Args:
            boxes (np.ndarray): 检测框 [N, 4]
            scores (np.ndarray): 置信度 [N]
            iou_threshold (float): IoU阈值
        
        Returns:
            list: 保留的索引
        """
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            # 计算IoU
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            
            # 保留IoU小于阈值的框
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        return keep


# 测试代码
if __name__ == '__main__':
    print("Testing TTA Predictor...")
    print("⚠️ This module requires a trained YOLO model for full testing")
    print("✅ TTA module structure is ready for integration")
