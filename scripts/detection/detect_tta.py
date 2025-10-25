"""
测试时增强 (TTA) 推理脚本
使用多种增强策略提升检测精度

用法:
    python detect_tta.py --weights best.pt --source test_images/ --tta-scales 0.8 1.0 1.2
"""

import os
import sys
import cv2
import argparse
import time
from pathlib import Path
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils import LOGGER

# 添加创新模块路径
sys.path.append(str(Path(__file__).parent))
from innovations.tta import TTAPredictor


class TTADetector:
    """
    TTA检测器
    
    整合测试时增强的完整推理流程
    """
    
    def __init__(self, 
                 weights,
                 scales=[0.8, 1.0, 1.2],
                 flips=[None, 'horizontal'],
                 rotations=[0],
                 fusion_method='wbf',
                 iou_threshold=0.5,
                 conf_threshold=0.25,
                 save_dir='runs/detect_tta'):
        """
        初始化TTA检测器
        
        Args:
            weights (str): 模型权重路径
            scales (list): 缩放比例列表
            flips (list): 翻转方式
            rotations (list): 旋转角度
            fusion_method (str): 融合方法
            iou_threshold (float): IoU阈值
            conf_threshold (float): 置信度阈值
            save_dir (str): 结果保存目录
        """
        self.weights = weights
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        LOGGER.info("=" * 80)
        LOGGER.info("🔍 TTA检测器初始化")
        LOGGER.info("=" * 80)
        
        # 加载模型
        LOGGER.info(f"📥 加载模型: {weights}")
        self.model = YOLO(weights)
        
        # 创建TTA预测器
        LOGGER.info("\n⚙️ TTA配置:")
        LOGGER.info(f"  📏 缩放比例: {scales}")
        LOGGER.info(f"  🔄 翻转方式: {flips}")
        LOGGER.info(f"  🔁 旋转角度: {rotations}")
        LOGGER.info(f"  🔗 融合方法: {fusion_method.upper()}")
        LOGGER.info(f"  📊 IoU阈值: {iou_threshold}")
        LOGGER.info(f"  📈 置信度阈值: {conf_threshold}")
        
        self.tta_predictor = TTAPredictor(
            model=self.model,
            scales=scales,
            flips=flips,
            rotations=rotations,
            fusion_method=fusion_method,
            iou_threshold=iou_threshold,
            conf_threshold=conf_threshold
        )
        
        # 类别名称
        self.class_names = ['harmful_rubbish', 'other_rubbish', 
                           'kitchen_rubbish', 'recyclable_rubbish']
        
        # 类别颜色
        self.colors = [
            (255, 0, 0),      # 有害垃圾 - 红色
            (128, 128, 128),  # 其他垃圾 - 灰色
            (0, 255, 0),      # 厨余垃圾 - 绿色
            (0, 0, 255)       # 可回收垃圾 - 蓝色
        ]
        
        LOGGER.info("=" * 80 + "\n")
    
    def _draw_detections(self, image, boxes, scores, labels):
        """
        在图像上绘制检测结果
        
        Args:
            image (np.ndarray): 输入图像
            boxes (np.ndarray): 检测框 [N, 4] (x1, y1, x2, y2)
            scores (np.ndarray): 置信度 [N]
            labels (np.ndarray): 类别标签 [N]
        
        Returns:
            np.ndarray: 绘制后的图像
        """
        result_img = image.copy()
        
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box.astype(int)
            color = self.colors[int(label)]
            
            # 绘制边界框
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签
            label_text = f"{self.class_names[int(label)]}: {score:.2f}"
            
            # 计算文字背景大小
            (text_width, text_height), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # 绘制文字背景
            cv2.rectangle(
                result_img,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width, y1),
                color,
                -1
            )
            
            # 绘制文字
            cv2.putText(
                result_img,
                label_text,
                (x1, y1 - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        return result_img
    
    def detect_image(self, image_path, save_result=True):
        """
        检测单张图像
        
        Args:
            image_path (str): 图像路径
            save_result (bool): 是否保存结果
        
        Returns:
            dict: 检测结果
        """
        # 读取图像
        image = cv2.imread(str(image_path))
        if image is None:
            LOGGER.error(f"❌ 无法读取图像: {image_path}")
            return None
        
        # TTA预测
        start_time = time.time()
        pred = self.tta_predictor.predict(image)
        inference_time = time.time() - start_time
        
        # 提取结果
        boxes = pred['boxes']
        scores = pred['scores']
        labels = pred['labels']
        
        num_detections = len(boxes)
        
        # 绘制结果
        result_img = self._draw_detections(image, boxes, scores, labels)
        
        # 保存结果
        if save_result:
            save_path = self.save_dir / Path(image_path).name
            cv2.imwrite(str(save_path), result_img)
        
        return {
            'image_path': str(image_path),
            'num_detections': num_detections,
            'boxes': boxes,
            'scores': scores,
            'labels': labels,
            'inference_time': inference_time
        }
    
    def detect_directory(self, source_dir, save_txt=False):
        """
        检测目录中的所有图像
        
        Args:
            source_dir (str): 图像目录
            save_txt (bool): 是否保存txt标注文件
        
        Returns:
            list: 所有检测结果
        """
        source_path = Path(source_dir)
        
        # 查找所有图像
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(source_path.glob(f'*{ext}')))
            image_files.extend(list(source_path.glob(f'*{ext.upper()}')))
        
        if len(image_files) == 0:
            LOGGER.error(f"❌ 未找到图像文件: {source_dir}")
            return []
        
        LOGGER.info(f"📁 找到 {len(image_files)} 张图像")
        LOGGER.info(f"💾 结果将保存到: {self.save_dir}\n")
        
        # 创建标签保存目录
        if save_txt:
            labels_dir = self.save_dir / 'labels'
            labels_dir.mkdir(exist_ok=True)
        
        all_results = []
        total_time = 0
        
        # 处理每张图像
        for image_path in tqdm(image_files, desc="检测进度"):
            result = self.detect_image(image_path, save_result=True)
            
            if result is not None:
                all_results.append(result)
                total_time += result['inference_time']
                
                # 保存txt标注
                if save_txt and result['num_detections'] > 0:
                    txt_path = labels_dir / f"{Path(image_path).stem}.txt"
                    
                    # 转换为YOLO格式 (归一化坐标)
                    h, w = cv2.imread(str(image_path)).shape[:2]
                    
                    with open(txt_path, 'w') as f:
                        for box, score, label in zip(result['boxes'], result['scores'], result['labels']):
                            x1, y1, x2, y2 = box
                            
                            # 转换为中心点格式
                            x_center = ((x1 + x2) / 2) / w
                            y_center = ((y1 + y2) / 2) / h
                            width = (x2 - x1) / w
                            height = (y2 - y1) / h
                            
                            f.write(f"{int(label)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        # 统计信息
        LOGGER.info("\n" + "=" * 80)
        LOGGER.info("📊 检测统计")
        LOGGER.info("=" * 80)
        LOGGER.info(f"总图像数: {len(image_files)}")
        LOGGER.info(f"成功检测: {len(all_results)}")
        LOGGER.info(f"总检测框数: {sum([r['num_detections'] for r in all_results])}")
        LOGGER.info(f"平均每张图像: {sum([r['num_detections'] for r in all_results]) / len(all_results):.2f} 个目标")
        LOGGER.info(f"总推理时间: {total_time:.2f} 秒")
        LOGGER.info(f"平均推理时间: {total_time / len(all_results):.3f} 秒/张")
        LOGGER.info(f"FPS: {len(all_results) / total_time:.2f}")
        
        # 类别统计
        all_labels = np.concatenate([r['labels'] for r in all_results if len(r['labels']) > 0])
        LOGGER.info("\n📋 类别分布:")
        for idx, class_name in enumerate(self.class_names):
            count = np.sum(all_labels == idx)
            percentage = count / len(all_labels) * 100 if len(all_labels) > 0 else 0
            LOGGER.info(f"  {class_name}: {count} ({percentage:.1f}%)")
        
        LOGGER.info("=" * 80 + "\n")
        
        return all_results


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='垃圾检测TTA推理系统')
    
    parser.add_argument('--weights', type=str, required=True,
                       help='模型权重路径')
    
    parser.add_argument('--source', type=str, required=True,
                       help='图像文件或目录')
    
    parser.add_argument('--tta-scales', nargs='+', type=float,
                       default=[0.8, 1.0, 1.2],
                       help='TTA缩放比例')
    
    parser.add_argument('--tta-flips', nargs='+', type=str,
                       default=['none', 'horizontal'],
                       help='TTA翻转方式 (none, horizontal, vertical)')
    
    parser.add_argument('--tta-rotations', nargs='+', type=float,
                       default=[0],
                       help='TTA旋转角度')
    
    parser.add_argument('--fusion', type=str, default='wbf',
                       choices=['wbf', 'nms'],
                       help='结果融合方法')
    
    parser.add_argument('--iou-threshold', type=float, default=0.5,
                       help='IoU阈值')
    
    parser.add_argument('--conf-threshold', type=float, default=0.25,
                       help='置信度阈值')
    
    parser.add_argument('--save-dir', type=str, default='runs/detect_tta',
                       help='结果保存目录')
    
    parser.add_argument('--save-txt', action='store_true',
                       help='保存txt标注文件')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 处理翻转参数
    flips = []
    for flip in args.tta_flips:
        if flip.lower() == 'none':
            flips.append(None)
        else:
            flips.append(flip.lower())
    
    # 创建检测器
    detector = TTADetector(
        weights=args.weights,
        scales=args.tta_scales,
        flips=flips,
        rotations=args.tta_rotations,
        fusion_method=args.fusion,
        iou_threshold=args.iou_threshold,
        conf_threshold=args.conf_threshold,
        save_dir=args.save_dir
    )
    
    # 检测
    source_path = Path(args.source)
    
    if source_path.is_file():
        # 单张图像
        LOGGER.info("🖼️ 检测单张图像...")
        result = detector.detect_image(args.source, save_result=True)
        
        if result:
            LOGGER.info(f"\n✅ 检测完成!")
            LOGGER.info(f"  检测到: {result['num_detections']} 个目标")
            LOGGER.info(f"  推理时间: {result['inference_time']:.3f} 秒")
    
    elif source_path.is_dir():
        # 目录
        LOGGER.info("📁 检测目录中的图像...\n")
        detector.detect_directory(args.source, save_txt=args.save_txt)
    
    else:
        LOGGER.error(f"❌ 无效的源路径: {args.source}")


if __name__ == '__main__':
    main()
