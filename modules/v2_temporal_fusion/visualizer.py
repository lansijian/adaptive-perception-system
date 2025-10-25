"""
动态可视化引擎 (Dynamic Visualizer)
生成炫酷的实时可视化效果，展示轨迹预测和分类过程

核心功能:
- 轨迹热图渲染
- 实时概率曲线
- 3D轨迹可视化
- 粒子效果动画
- 分类置信度仪表盘
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from typing import List, Tuple, Dict, Optional
import colorsys


class DynamicVisualizer:
    """
    动态可视化器
    
    提供多种可视化效果，让演示"眼前一亮"
    
    Args:
        image_size (tuple): 图像尺寸 (H, W)
        fps (int): 帧率
        style (str): 可视化风格 ('futuristic', 'minimal', 'particle')
    """
    
    def __init__(self, image_size=(640, 640), fps=30, style='futuristic'):
        self.image_size = image_size
        self.fps = fps
        self.style = style
        
        # 颜色方案
        self.class_colors = {
            0: (255, 50, 50),    # 有害垃圾 - 红色
            1: (150, 150, 150),  # 其他垃圾 - 灰色
            2: (50, 255, 50),    # 厨余垃圾 - 绿色
            3: (50, 150, 255)    # 可回收垃圾 - 蓝色
        }
        
        # 轨迹历史
        self.trajectory_history = {}
        self.max_history = 30
        
        # 粒子系统
        self.particle_system = ParticleSystem()
        
        # 概率历史（用于绘制曲线）
        self.prob_history = {i: [] for i in range(4)}
        self.max_prob_history = 100
    
    def visualize_frame(self, 
                       frame,
                       detections,
                       trajectories,
                       probabilities,
                       motion_flow=None):
        """
        可视化单帧
        
        Args:
            frame (np.ndarray): 原始帧 [H, W, 3]
            detections (list): 检测结果 [(x, y, w, h, class_id, conf), ...]
            trajectories (dict): 轨迹数据 {obj_id: [(x, y), ...]}
            probabilities (dict): 分类概率 {obj_id: [p0, p1, p2, p3]}
            motion_flow (np.ndarray): 运动流 [H, W, 2]
        
        Returns:
            np.ndarray: 可视化后的帧
        """
        # 创建画布
        vis_frame = frame.copy()
        
        # 绘制运动流（背景）
        if motion_flow is not None:
            vis_frame = self._draw_motion_flow(vis_frame, motion_flow)
        
        # 绘制轨迹热图
        vis_frame = self._draw_trajectory_heatmap(vis_frame, trajectories)
        
        # 绘制检测框和标签
        vis_frame = self._draw_detections(vis_frame, detections)
        
        # 绘制轨迹线
        vis_frame = self._draw_trajectory_lines(vis_frame, trajectories)
        
        # 绘制粒子效果
        if self.style == 'particle':
            vis_frame = self._draw_particles(vis_frame, detections)
        
        # 添加信息面板
        vis_frame = self._draw_info_panel(vis_frame, detections, probabilities)
        
        return vis_frame
    
    def _draw_motion_flow(self, frame, motion_flow, alpha=0.3):
        """
        绘制运动流场
        
        Args:
            frame (np.ndarray): 输入帧
            motion_flow (np.ndarray): [H, W, 2] 运动流
            alpha (float): 透明度
        
        Returns:
            np.ndarray: 绘制后的帧
        """
        h, w = motion_flow.shape[:2]
        
        # 计算流的幅度
        magnitude = np.sqrt(motion_flow[..., 0]**2 + motion_flow[..., 1]**2)
        magnitude = np.clip(magnitude / magnitude.max(), 0, 1)
        
        # 使用jet colormap
        colormap = cm.get_cmap('jet')
        flow_colored = (colormap(magnitude)[:, :, :3] * 255).astype(np.uint8)
        
        # 调整大小匹配frame
        if flow_colored.shape[:2] != frame.shape[:2]:
            flow_colored = cv2.resize(flow_colored, (frame.shape[1], frame.shape[0]))
        
        # Alpha混合
        frame = cv2.addWeighted(frame, 1 - alpha, flow_colored, alpha, 0)
        
        return frame
    
    def _draw_trajectory_heatmap(self, frame, trajectories):
        """
        绘制轨迹热图（核心炫酷效果）
        
        Args:
            frame (np.ndarray): 输入帧
            trajectories (dict): {obj_id: [(x, y), ...]}
        
        Returns:
            np.ndarray: 绘制后的帧
        """
        # 创建热图画布
        heatmap = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.float32)
        
        for obj_id, traj in trajectories.items():
            if len(traj) < 2:
                continue
            
            # 绘制高斯核
            for i, (x, y) in enumerate(traj):
                x, y = int(x), int(y)
                if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                    # 强度随时间衰减
                    intensity = (i + 1) / len(traj)
                    
                    # 绘制高斯斑点
                    radius = 15
                    y1, y2 = max(0, y-radius), min(frame.shape[0], y+radius)
                    x1, x2 = max(0, x-radius), min(frame.shape[1], x+radius)
                    
                    Y, X = np.ogrid[y1:y2, x1:x2]
                    dist = np.sqrt((X - x)**2 + (Y - y)**2)
                    gaussian = np.exp(-(dist**2) / (2 * (radius/2)**2))
                    
                    heatmap[y1:y2, x1:x2] += gaussian * intensity
        
        # 归一化热图
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        
        # 应用颜色映射
        heatmap_colored = (cm.get_cmap('hot')(heatmap)[:, :, :3] * 255).astype(np.uint8)
        
        # Alpha混合
        mask = heatmap > 0.1
        frame[mask] = cv2.addWeighted(
            frame[mask],
            0.6,
            heatmap_colored[mask],
            0.4,
            0
        )
        
        return frame
    
    def _draw_detections(self, frame, detections):
        """
        绘制检测框和标签
        
        Args:
            frame (np.ndarray): 输入帧
            detections (list): [(x, y, w, h, class_id, conf), ...]
        
        Returns:
            np.ndarray: 绘制后的帧
        """
        class_names = ['有害', '其他', '厨余', '可回收']
        
        for det in detections:
            x, y, w, h, class_id, conf = det
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
            
            color = self.class_colors[class_id]
            
            # 绘制主边界框
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # 绘制发光效果（外层半透明框）
            if self.style == 'futuristic':
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1-3, y1-3), (x2+3, y2+3), color, 3)
                frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
            
            # 绘制标签背景
            label = f"{class_names[class_id]} {conf:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            cv2.rectangle(
                frame,
                (x1, y1 - text_h - baseline - 10),
                (x1 + text_w + 10, y1),
                color,
                -1
            )
            
            # 绘制文字
            cv2.putText(
                frame,
                label,
                (x1 + 5, y1 - baseline - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
            
            # 绘制置信度条
            conf_bar_width = int(w * conf)
            cv2.rectangle(
                frame,
                (x1, y2 + 2),
                (x1 + conf_bar_width, y2 + 6),
                color,
                -1
            )
        
        return frame
    
    def _draw_trajectory_lines(self, frame, trajectories):
        """
        绘制轨迹线
        
        Args:
            frame (np.ndarray): 输入帧
            trajectories (dict): {obj_id: [(x, y), ...]}
        
        Returns:
            np.ndarray: 绘制后的帧
        """
        for obj_id, traj in trajectories.items():
            if len(traj) < 2:
                continue
            
            # 获取颜色（根据obj_id）
            color = self.class_colors.get(obj_id % 4, (255, 255, 255))
            
            # 绘制轨迹线段
            for i in range(len(traj) - 1):
                pt1 = (int(traj[i][0]), int(traj[i][1]))
                pt2 = (int(traj[i+1][0]), int(traj[i+1][1]))
                
                # 线宽随时间变化
                thickness = max(1, int(3 * (i + 1) / len(traj)))
                
                # 透明度渐变
                alpha = (i + 1) / len(traj)
                overlay = frame.copy()
                cv2.line(overlay, pt1, pt2, color, thickness)
                frame = cv2.addWeighted(frame, 1 - alpha * 0.3, overlay, alpha * 0.3, 0)
            
            # 绘制预测部分（虚线）
            if len(traj) > 5:
                # 这里假设后面是预测部分
                pred_start = len(traj) // 2
                for i in range(pred_start, len(traj) - 1):
                    pt1 = (int(traj[i][0]), int(traj[i][1]))
                    pt2 = (int(traj[i+1][0]), int(traj[i+1][1]))
                    
                    # 虚线效果
                    self._draw_dashed_line(frame, pt1, pt2, color, 2)
        
        return frame
    
    def _draw_dashed_line(self, frame, pt1, pt2, color, thickness):
        """绘制虚线"""
        dist = np.linalg.norm(np.array(pt2) - np.array(pt1))
        num_dashes = int(dist / 10)
        
        for i in range(num_dashes):
            if i % 2 == 0:  # 只绘制偶数段
                t1 = i / num_dashes
                t2 = (i + 1) / num_dashes
                p1 = (
                    int(pt1[0] + (pt2[0] - pt1[0]) * t1),
                    int(pt1[1] + (pt2[1] - pt1[1]) * t1)
                )
                p2 = (
                    int(pt1[0] + (pt2[0] - pt1[0]) * t2),
                    int(pt1[1] + (pt2[1] - pt1[1]) * t2)
                )
                cv2.line(frame, p1, p2, color, thickness)
    
    def _draw_particles(self, frame, detections):
        """
        绘制粒子效果
        
        Args:
            frame (np.ndarray): 输入帧
            detections (list): 检测结果
        
        Returns:
            np.ndarray: 绘制后的帧
        """
        # 为每个检测生成粒子
        for det in detections:
            x, y, w, h, class_id, conf = det
            center_x = int(x + w / 2)
            center_y = int(y + h / 2)
            color = self.class_colors[class_id]
            
            # 生成粒子
            self.particle_system.emit(center_x, center_y, color, num_particles=5)
        
        # 更新并绘制粒子
        frame = self.particle_system.update_and_draw(frame)
        
        return frame
    
    def _draw_info_panel(self, frame, detections, probabilities):
        """
        绘制信息面板（右侧）
        
        Args:
            frame (np.ndarray): 输入帧
            detections (list): 检测结果
            probabilities (dict): 概率字典
        
        Returns:
            np.ndarray: 绘制后的帧
        """
        panel_width = 250
        h, w = frame.shape[:2]
        
        # 创建半透明面板
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - panel_width, 0), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # 绘制标题
        cv2.putText(
            frame,
            "Classification",
            (w - panel_width + 10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        # 绘制类别概率条
        class_names = ['Harmful', 'Other', 'Kitchen', 'Recyclable']
        y_offset = 60
        
        for i, name in enumerate(class_names):
            # 获取平均概率（如果有多个检测）
            avg_prob = 0
            if probabilities:
                probs = [p[i] for p in probabilities.values() if len(p) > i]
                avg_prob = np.mean(probs) if probs else 0
            
            # 更新历史
            self.prob_history[i].append(avg_prob)
            if len(self.prob_history[i]) > self.max_prob_history:
                self.prob_history[i].pop(0)
            
            # 绘制名称
            color = self.class_colors[i]
            cv2.putText(
                frame,
                name,
                (w - panel_width + 10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
            
            # 绘制概率条
            bar_length = int((panel_width - 30) * avg_prob)
            cv2.rectangle(
                frame,
                (w - panel_width + 10, y_offset + 5),
                (w - panel_width + 10 + bar_length, y_offset + 20),
                color,
                -1
            )
            
            # 绘制概率值
            cv2.putText(
                frame,
                f"{avg_prob:.2f}",
                (w - 50, y_offset + 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1
            )
            
            y_offset += 40
        
        # 绘制统计信息
        y_offset += 20
        cv2.putText(
            frame,
            f"Total: {len(detections)}",
            (w - panel_width + 10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        
        return frame
    
    def create_probability_curve_animation(self, save_path='prob_curve.mp4'):
        """
        创建概率曲线动画（用于演示）
        
        Args:
            save_path (str): 保存路径
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        class_names = ['Harmful', 'Other', 'Kitchen', 'Recyclable']
        colors = ['red', 'gray', 'green', 'blue']
        
        for i, (name, color) in enumerate(zip(class_names, colors)):
            if self.prob_history[i]:
                ax.plot(self.prob_history[i], label=name, color=color, linewidth=2)
        
        ax.set_xlabel('Frame')
        ax.set_ylabel('Probability')
        ax.set_title('Classification Probability Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(save_path.replace('.mp4', '.png'), dpi=150)
        plt.close()


class ParticleSystem:
    """
    粒子系统
    用于生成动态粒子效果
    """
    
    def __init__(self):
        self.particles = []
    
    def emit(self, x, y, color, num_particles=10):
        """
        发射粒子
        
        Args:
            x, y (int): 发射位置
            color (tuple): 粒子颜色
            num_particles (int): 粒子数量
        """
        for _ in range(num_particles):
            particle = {
                'x': x,
                'y': y,
                'vx': np.random.randn() * 2,
                'vy': np.random.randn() * 2 - 1,  # 向上偏移
                'life': 30,
                'max_life': 30,
                'color': color
            }
            self.particles.append(particle)
    
    def update_and_draw(self, frame):
        """
        更新并绘制粒子
        
        Args:
            frame (np.ndarray): 输入帧
        
        Returns:
            np.ndarray: 绘制后的帧
        """
        # 更新粒子
        alive_particles = []
        
        for p in self.particles:
            # 更新位置
            p['x'] += p['vx']
            p['y'] += p['vy']
            
            # 应用重力
            p['vy'] += 0.2
            
            # 减少生命
            p['life'] -= 1
            
            # 绘制粒子
            if p['life'] > 0:
                alpha = p['life'] / p['max_life']
                size = max(1, int(3 * alpha))
                
                x, y = int(p['x']), int(p['y'])
                if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                    cv2.circle(frame, (x, y), size, p['color'], -1)
                
                alive_particles.append(p)
        
        self.particles = alive_particles
        
        return frame


class TrajectoryHeatmap:
    """
    轨迹热图生成器
    专门用于生成高质量的轨迹热图
    """
    
    def __init__(self, size=(640, 640)):
        self.size = size
        self.heatmap = np.zeros(size, dtype=np.float32)
    
    def add_point(self, x, y, intensity=1.0):
        """添加轨迹点"""
        if 0 <= x < self.size[1] and 0 <= y < self.size[0]:
            self.heatmap[int(y), int(x)] += intensity
    
    def get_colored_heatmap(self, colormap='hot'):
        """获取彩色热图"""
        normalized = self.heatmap / (self.heatmap.max() + 1e-6)
        colored = (cm.get_cmap(colormap)(normalized)[:, :, :3] * 255).astype(np.uint8)
        return colored
    
    def reset(self):
        """重置热图"""
        self.heatmap.fill(0)


# 测试代码
if __name__ == '__main__':
    print("测试动态可视化器...")
    
    # 创建可视化器
    visualizer = DynamicVisualizer(
        image_size=(640, 640),
        fps=30,
        style='futuristic'
    )
    
    # 创建测试帧
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    
    # 模拟检测结果
    detections = [
        (100, 100, 80, 80, 0, 0.95),
        (300, 200, 60, 60, 2, 0.88)
    ]
    
    # 模拟轨迹
    trajectories = {
        0: [(100 + i*5, 100 + i*3) for i in range(20)],
        1: [(300 + i*3, 200 - i*2) for i in range(15)]
    }
    
    # 模拟概率
    probabilities = {
        0: [0.95, 0.02, 0.02, 0.01],
        1: [0.01, 0.05, 0.88, 0.06]
    }
    
    # 可视化
    vis_frame = visualizer.visualize_frame(
        frame, detections, trajectories, probabilities
    )
    
    print(f"✅ 可视化帧形状: {vis_frame.shape}")
    print(f"✅ 检测数量: {len(detections)}")
    print(f"✅ 轨迹数量: {len(trajectories)}")
    
    print("\n✅ 动态可视化器测试成功!")
