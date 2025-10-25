"""
模型评估脚本
提供完整的评估指标和可视化分析

功能:
- 计算mAP, Precision, Recall等指标
- 生成混淆矩阵
- 类别性能分析
- 可视化结果
"""

import os
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
from ultralytics.utils import LOGGER


class ModelEvaluator:
    """
    模型评估器
    """
    
    def __init__(self, weights, data, save_dir='runs/evaluate'):
        """
        初始化评估器
        
        Args:
            weights (str): 模型权重路径
            data (str): 数据集配置文件
            save_dir (str): 结果保存目录
        """
        self.weights = weights
        self.data = data
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        LOGGER.info("=" * 80)
        LOGGER.info("📊 模型评估器初始化")
        LOGGER.info("=" * 80)
        LOGGER.info(f"🏋️ 模型权重: {weights}")
        LOGGER.info(f"📁 数据集配置: {data}")
        LOGGER.info(f"💾 保存目录: {save_dir}")
        LOGGER.info("=" * 80 + "\n")
        
        # 加载模型
        LOGGER.info("📥 加载模型...")
        self.model = YOLO(weights)
        
        # 类别名称
        self.class_names = ['harmful_rubbish', 'other_rubbish', 
                           'kitchen_rubbish', 'recyclable_rubbish']
        self.class_names_cn = ['有害垃圾', '其他垃圾', '厨余垃圾', '可回收垃圾']
    
    def evaluate(self, split='val', save_json=True, plots=True):
        """
        执行评估
        
        Args:
            split (str): 数据集划分 ('train', 'val', 'test')
            save_json (bool): 保存JSON结果
            plots (bool): 生成可视化图表
        
        Returns:
            dict: 评估结果
        """
        LOGGER.info(f"🔍 评估 {split} 数据集...")
        
        # 验证模型
        results = self.model.val(
            data=self.data,
            split=split,
            save_json=save_json,
            plots=plots,
            project=str(self.save_dir.parent),
            name=self.save_dir.name
        )
        
        # 提取指标
        metrics = self._extract_metrics(results)
        
        # 打印结果
        self._print_metrics(metrics)
        
        # 生成可视化
        if plots:
            self._plot_metrics(metrics)
        
        # 保存结果
        self._save_results(metrics)
        
        return metrics
    
    def _extract_metrics(self, results):
        """
        提取评估指标
        
        Args:
            results: YOLO验证结果
        
        Returns:
            dict: 指标字典
        """
        metrics = {
            'mAP50': 0.0,
            'mAP50-95': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'per_class': {}
        }
        
        try:
            # 整体指标
            if hasattr(results, 'results_dict'):
                res_dict = results.results_dict
                metrics['mAP50'] = res_dict.get('metrics/mAP50(B)', 0.0)
                metrics['mAP50-95'] = res_dict.get('metrics/mAP50-95(B)', 0.0)
                metrics['precision'] = res_dict.get('metrics/precision(B)', 0.0)
                metrics['recall'] = res_dict.get('metrics/recall(B)', 0.0)
            
            # 每个类别的指标
            if hasattr(results, 'box'):
                box_metrics = results.box
                
                if hasattr(box_metrics, 'ap'):
                    ap_per_class = box_metrics.ap
                    
                    for idx, class_name in enumerate(self.class_names):
                        if idx < len(ap_per_class):
                            metrics['per_class'][class_name] = {
                                'ap50': float(ap_per_class[idx]),
                                'precision': 0.0,
                                'recall': 0.0
                            }
                
                # 提取precision和recall
                if hasattr(box_metrics, 'p') and hasattr(box_metrics, 'r'):
                    for idx, class_name in enumerate(self.class_names):
                        if idx < len(box_metrics.p):
                            if class_name in metrics['per_class']:
                                metrics['per_class'][class_name]['precision'] = float(box_metrics.p[idx])
                                metrics['per_class'][class_name]['recall'] = float(box_metrics.r[idx])
        
        except Exception as e:
            LOGGER.warning(f"⚠️ 提取指标时出错: {e}")
        
        return metrics
    
    def _print_metrics(self, metrics):
        """
        打印评估指标
        
        Args:
            metrics (dict): 指标字典
        """
        LOGGER.info("\n" + "=" * 80)
        LOGGER.info("📈 评估结果")
        LOGGER.info("=" * 80)
        
        # 整体指标
        LOGGER.info("\n🎯 整体性能:")
        LOGGER.info(f"  mAP@0.5     : {metrics['mAP50']:.4f}")
        LOGGER.info(f"  mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
        LOGGER.info(f"  Precision   : {metrics['precision']:.4f}")
        LOGGER.info(f"  Recall      : {metrics['recall']:.4f}")
        
        # 每个类别的指标
        if metrics['per_class']:
            LOGGER.info("\n📋 各类别性能:")
            LOGGER.info(f"{'类别':<20} {'AP@0.5':<12} {'Precision':<12} {'Recall':<12}")
            LOGGER.info("-" * 60)
            
            for idx, (class_name, class_metrics) in enumerate(metrics['per_class'].items()):
                class_name_cn = self.class_names_cn[idx] if idx < len(self.class_names_cn) else class_name
                LOGGER.info(
                    f"{class_name_cn:<20} "
                    f"{class_metrics.get('ap50', 0.0):<12.4f} "
                    f"{class_metrics.get('precision', 0.0):<12.4f} "
                    f"{class_metrics.get('recall', 0.0):<12.4f}"
                )
        
        LOGGER.info("=" * 80 + "\n")
    
    def _plot_metrics(self, metrics):
        """
        生成可视化图表
        
        Args:
            metrics (dict): 指标字典
        """
        LOGGER.info("📊 生成可视化图表...")
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False
        
        if not metrics['per_class']:
            LOGGER.warning("⚠️ 没有每类别指标，跳过可视化")
            return
        
        # 1. 每类别性能对比
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        class_names = list(metrics['per_class'].keys())
        class_names_display = self.class_names_cn[:len(class_names)]
        
        ap_values = [metrics['per_class'][c].get('ap50', 0.0) for c in class_names]
        precision_values = [metrics['per_class'][c].get('precision', 0.0) for c in class_names]
        recall_values = [metrics['per_class'][c].get('recall', 0.0) for c in class_names]
        
        # AP@0.5
        axes[0].bar(class_names_display, ap_values, color='skyblue')
        axes[0].set_title('AP@0.5 by Class', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('AP@0.5')
        axes[0].set_ylim([0, 1])
        axes[0].grid(axis='y', alpha=0.3)
        
        # Precision
        axes[1].bar(class_names_display, precision_values, color='lightcoral')
        axes[1].set_title('Precision by Class', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Precision')
        axes[1].set_ylim([0, 1])
        axes[1].grid(axis='y', alpha=0.3)
        
        # Recall
        axes[2].bar(class_names_display, recall_values, color='lightgreen')
        axes[2].set_title('Recall by Class', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Recall')
        axes[2].set_ylim([0, 1])
        axes[2].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / 'class_performance.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # 2. 整体指标雷达图
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        categories = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
        values = [
            metrics['mAP50'],
            metrics['mAP50-95'],
            metrics['precision'],
            metrics['recall']
        ]
        
        # 添加第一个点以闭合图形
        values += values[:1]
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label='Model Performance')
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, size=10)
        ax.set_ylim(0, 1)
        ax.set_title('Overall Performance Radar Chart', size=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / 'performance_radar.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        LOGGER.info(f"✅ 图表保存到: {self.save_dir}")
    
    def _save_results(self, metrics):
        """
        保存评估结果
        
        Args:
            metrics (dict): 指标字典
        """
        results_file = self.save_dir / 'evaluation_results.json'
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=4, ensure_ascii=False)
        
        LOGGER.info(f"💾 结果保存到: {results_file}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='垃圾检测模型评估系统')
    
    parser.add_argument('--weights', type=str, required=True,
                       help='模型权重路径')
    
    parser.add_argument('--data', type=str, required=True,
                       help='数据集配置文件')
    
    parser.add_argument('--split', type=str, default='val',
                       choices=['train', 'val', 'test'],
                       help='数据集划分')
    
    parser.add_argument('--save-dir', type=str, default='runs/evaluate',
                       help='结果保存目录')
    
    parser.add_argument('--save-json', action='store_true',
                       help='保存JSON结果')
    
    parser.add_argument('--no-plots', action='store_true',
                       help='不生成可视化图表')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 创建评估器
    evaluator = ModelEvaluator(
        weights=args.weights,
        data=args.data,
        save_dir=args.save_dir
    )
    
    # 执行评估
    metrics = evaluator.evaluate(
        split=args.split,
        save_json=args.save_json,
        plots=not args.no_plots
    )
    
    LOGGER.info("✅ 评估完成!")


if __name__ == '__main__':
    main()
