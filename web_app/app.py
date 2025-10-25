# -*- coding: utf-8 -*-
"""
垃圾识别网页应用 - Flask后端API
基于V2垃圾检测系统构建
"""

import os
import io
import base64
from flask import Flask, request, jsonify, render_template, send_from_directory, Response
from flask_cors import CORS
from PIL import Image
import torch
from ultralytics import YOLO
import numpy as np
import cv2
from werkzeug.utils import secure_filename
import json
from datetime import datetime

app = Flask(__name__)
CORS(app)

# 配置
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
STATIC_FOLDER = os.path.join(os.path.dirname(__file__), 'static')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'runs', 'train_v2_complete', 'v2_complete', 'weights', 'best.pt')

# 确保目录存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# 垃圾分类标签映射（基于Myvoc.yaml的真实训练类别）
GARBAGE_CLASSES = {
    0: {'name': 'Harmful', 'name_cn': '有害垃圾', 'color': '#ef4444', 'icon': '☠️'},      # harmful_rubbish - 电池、灯管等
    1: {'name': 'Other', 'name_cn': '其他垃圾', 'color': '#6b7280', 'icon': '🗑️'},        # other_rubbish - 烟头、尘土等  
    2: {'name': 'Kitchen', 'name_cn': '厨余垃圾', 'color': '#84cc16', 'icon': '🍃'},      # kitchen_rubbish - 果皮、剩菜等
    3: {'name': 'Recyclable', 'name_cn': '可回收垃圾', 'color': '#22c55e', 'icon': '♻️'}, # recyclable_rubbish - 纸类、塑料等
}

# 全局变量存储模型
model = None

def load_model():
    """加载YOLO模型"""
    global model
    try:
        # 检查模型文件
        abs_model_path = os.path.abspath(MODEL_PATH)
        print(f"📍 检查模型路径: {abs_model_path}")
        
        if not os.path.exists(abs_model_path):
            print(f"❌ 模型文件不存在: {abs_model_path}")
            return False
        
        # 检查文件大小
        file_size = os.path.getsize(abs_model_path) / 1024 / 1024
        print(f"📦 模型文件大小: {file_size:.1f} MB")
        
        if file_size < 1:
            print("⚠️  模型文件太小，可能损坏")
            return False
        
        # 尝试加载模型
        print(f"🤖 正在加载YOLO模型...")
        model = YOLO(abs_model_path)
        
        # 验证模型
        if model is not None:
            print("✅ 模型加载成功!")
            # 获取模型信息
            try:
                model_info = model.info(detailed=False)
                print(f"📊 模型信息: {len(model.names)} 个类别")
            except:
                print("📊 模型基本验证通过")
            return True
        else:
            print("❌ 模型对象为空")
            return False
            
    except ImportError as e:
        print(f"❌ 导入错误: {str(e)}")
        print("💡 请确保已安装 ultralytics: pip install ultralytics")
        return False
    except Exception as e:
        print(f"❌ 模型加载失败: {str(e)}")
        print(f"🔍 错误类型: {type(e).__name__}")
        return False

def allowed_file(filename):
    """检查文件扩展名"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

def process_detection_results(results, image_path):
    """处理检测结果"""
    detections = []
    
    if not results or len(results) == 0:
        return detections
    
    result = results[0]  # 取第一个结果
    
    if result.boxes is not None:
        boxes = result.boxes.cpu().numpy()
        
        for box in boxes:
            # 获取边界框坐标
            x1, y1, x2, y2 = box.xyxy[0]
            confidence = box.conf[0]
            class_id = int(box.cls[0])
            
            # 获取类别信息
            class_info = GARBAGE_CLASSES.get(class_id, {
                'name': f'Unknown_{class_id}',
                'name_cn': f'未知类别_{class_id}', 
                'color': '#6b7280', 
                'icon': '❓'
            })
            
            detection = {
                'class_id': class_id,
                'class_name': class_info['name'],  # 英文名称，用于图片标注
                'class_name_cn': class_info.get('name_cn', class_info['name']),  # 中文名称，用于网页显示
                'confidence': float(confidence),
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'color': class_info['color'],
                'icon': class_info['icon']
            }
            
            detections.append(detection)
    
    return detections

def draw_detections_on_image(image_path, detections):
    """在图片上绘制检测结果"""
    try:
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            return None
            
        # 绘制检测框和标签
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            color_hex = detection['color']
            
            # 将十六进制颜色转换为BGR
            color_rgb = tuple(int(color_hex[i:i+2], 16) for i in (1, 3, 5))
            color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])  # RGB to BGR
            
            # 绘制边界框
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color_bgr, 2)
            
            # 绘制标签背景
            label = f"{class_name}: {confidence:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(image, (int(x1), int(y1) - text_height - 10), 
                         (int(x1) + text_width, int(y1)), color_bgr, -1)
            
            # 绘制标签文字
            cv2.putText(image, label, (int(x1), int(y1) - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # 保存结果图片
        result_filename = f"result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
        cv2.imwrite(result_path, image)
        
        return result_filename
        
    except Exception as e:
        print(f"绘制检测结果时出错: {str(e)}")
        return None

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/api/status')
def status():
    """API状态检查"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'model_path': MODEL_PATH,
        'supported_formats': ['png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'],
        'classes': GARBAGE_CLASSES
    })

@app.route('/api/detect', methods=['POST'])
def detect_garbage():
    """垃圾检测API"""
    if model is None:
        return jsonify({'error': '模型未加载', 'success': False}), 500
    
    if 'file' not in request.files:
        return jsonify({'error': '未找到上传文件', 'success': False}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': '未选择文件', 'success': False}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': '不支持的文件格式', 'success': False}), 400
    
    try:
        # 保存上传的文件
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # 进行检测
        print(f"正在检测图片: {filepath}")
        results = model(filepath)
        
        # 处理检测结果
        detections = process_detection_results(results, filepath)
        
        # 绘制检测结果
        result_image = draw_detections_on_image(filepath, detections)
        
        # 统计检测结果（网页显示用中文）
        detection_stats = {}
        for detection in detections:
            class_name_cn = detection['class_name_cn']  # 使用中文名称用于网页显示
            if class_name_cn not in detection_stats:
                detection_stats[class_name_cn] = {
                    'count': 0,
                    'color': detection['color'],
                    'icon': detection['icon']
                }
            detection_stats[class_name_cn]['count'] += 1
        
        response = {
            'success': True,
            'detections': detections,
            'detection_count': len(detections),
            'detection_stats': detection_stats,
            'original_image': filename,
            'result_image': result_image,
            'processing_time': '快速检测完成'
        }
        
        print(f"✅ 检测完成: 发现 {len(detections)} 个目标")
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ 检测过程中出错: {str(e)}")
        return jsonify({'error': f'检测失败: {str(e)}', 'success': False}), 500

# 全局变量存储实时处理状态
video_processing_status = {
    'active': False,
    'total_frames': 0,
    'current_frame': 0,
    'fps': 0,
    'session_id': None
}

# 实时视频流生成器
def generate_video_stream(video_path):
    """生成实时视频流，类似本地检测的效果"""
    import base64
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        yield f"data: {{\"error\": \"无法打开视频文件\"}}\n\n"
        return
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"🎬 开始视频流: {total_frames} 帧, {fps:.1f} FPS")
    
    frame_count = 0
    detection_stats = {}
    
    while cap.isOpened():
        success, frame = cap.read()
        
        if not success:
            # 视频结束
            yield f"data: {{\"type\": \"complete\", \"message\": \"视频播放完毕\"}}\n\n"
            break
        
        frame_count += 1
        
        # 进行检测 - 就像本地版本一样简单
        results = model(frame)
        
        # 统计检测结果
        current_detections = {}
        if results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0].cpu().numpy())
                class_info = GARBAGE_CLASSES.get(class_id, {'name_cn': '未知'})
                class_name = class_info['name_cn']
                current_detections[class_name] = current_detections.get(class_name, 0) + 1
        
        # 绘制检测结果 - 使用YOLO内置绘制
        annotated_frame = results[0].plot()
        
        # 将帧编码为base64
        _, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # 计算进度
        progress = (frame_count / total_frames) * 100
        
        # 发送帧数据
        frame_data = {
            "type": "frame",
            "frame": frame_base64,
            "frame_number": frame_count,
            "total_frames": total_frames,
            "progress": progress,
            "detections": current_detections,
            "fps": fps
        }
        
        yield f"data: {json.dumps(frame_data)}\n\n"
        
        # 控制帧率 - 避免过快
        import time
        time.sleep(1.0 / min(fps, 30))  # 最大30FPS
    
    cap.release()
    print("✅ 视频流结束")

def process_video_realtime(video_path, session_id):
    """实时处理视频文件，逐帧生成检测结果"""
    global video_processing_status
    
    try:
        # 使用OpenCV读取视频
        cap = cv2.VideoCapture(video_path)
        
        # 获取视频信息
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 更新处理状态
        video_processing_status.update({
            'active': True,
            'total_frames': total_frames,
            'current_frame': 0,
            'fps': fps,
            'session_id': session_id
        })
        
        print(f"开始实时处理视频: {total_frames} 帧, {fps} FPS, {width}x{height}")
        
        # 创建帧输出目录
        frames_dir = os.path.join(app.config['UPLOAD_FOLDER'], f'frames_{session_id}')
        os.makedirs(frames_dir, exist_ok=True)
        
        frame_count = 0
        total_detections = []
        
        while True:
            if not video_processing_status['active']:
                print("处理被停止")
                break
                
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            video_processing_status['current_frame'] = frame_count
            
            # 进行检测
            results = model(frame)
            
            # 处理检测结果并绘制
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    boxes = result.boxes.cpu().numpy()
                    
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0]
                        confidence = box.conf[0]
                        class_id = int(box.cls[0])
                        
                        # 只显示高置信度的检测结果
                        if confidence > 0.5:
                            # 获取类别信息
                            class_info = GARBAGE_CLASSES.get(class_id, {
                                'name': f'Unknown_{class_id}',
                                'color': '#6b7280'
                            })
                            
                            # 转换颜色
                            color_hex = class_info['color']
                            color_rgb = tuple(int(color_hex[i:i+2], 16) for i in (1, 3, 5))
                            color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
                            
                            # 绘制检测框
                            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color_bgr, 2)
                            
                            # 绘制标签
                            label = f"{class_info['name']}: {confidence:.2f}"
                            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                            cv2.rectangle(frame, (int(x1), int(y1) - text_height - 10), 
                                        (int(x1) + text_width, int(y1)), color_bgr, -1)
                            cv2.putText(frame, label, (int(x1), int(y1) - 5), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                            
                            # 记录检测结果
                            total_detections.append({
                                'frame': frame_count,
                                'class_name': class_info['name_cn'],  # 使用中文名称
                                'confidence': float(confidence)
                            })
            
            # 保存处理后的帧为图片
            frame_filename = f'frame_{frame_count:06d}.jpg'
            frame_path = os.path.join(frames_dir, frame_filename)
            
            # 确保图片保存成功
            success = cv2.imwrite(frame_path, frame)
            if success:
                print(f"帧 {frame_count} 保存成功: {frame_filename}")
            else:
                print(f"帧 {frame_count} 保存失败: {frame_filename}")
            
            # 每10帧打印一次进度
            if frame_count % 10 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"处理进度: {frame_count}/{total_frames} ({progress:.1f}%)")
        
        # 释放资源
        cap.release()
        
        # 统计检测结果
        detection_stats = {}
        for detection in total_detections:
            class_name = detection['class_name']
            if class_name not in detection_stats:
                detection_stats[class_name] = 0
            detection_stats[class_name] += 1
        
        video_processing_status['active'] = False
        
        print(f"实时处理完成: 共 {frame_count} 帧，检测到 {len(total_detections)} 个目标")
        
        return True, {
            'total_frames': frame_count,
            'detection_stats': detection_stats,
            'frames_dir': f'frames_{session_id}',
            'fps': fps
        }
        
    except Exception as e:
        print(f"实时处理出错: {str(e)}")
        video_processing_status['active'] = False
        return False, str(e)

@app.route('/api/detect/video', methods=['POST'])
def detect_video():
    """视频文件检测API - 返回session_id用于流媒体"""
    if model is None:
        return jsonify({'error': '模型未加载', 'success': False}), 500
    
    if 'video' not in request.files:
        return jsonify({'error': '未找到上传视频', 'success': False}), 400
    
    video_file = request.files['video']
    
    if video_file.filename == '':
        return jsonify({'error': '未选择视频文件', 'success': False}), 400
    
    # 检查视频格式
    allowed_video_types = ['video/mp4', 'video/avi', 'video/mov', 'video/mkv']
    if video_file.content_type not in allowed_video_types:
        return jsonify({'error': '不支持的视频格式', 'success': False}), 400
    
    try:
        # 保存视频文件
        filename = secure_filename(video_file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        session_id = f"video_{timestamp}"
        video_filename = f"{session_id}_{filename}"
        
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], video_filename)
        video_file.save(video_path)
        
        print(f"✅ 视频上传成功: {video_path}")
        
        response = {
            'success': True,
            'message': '视频上传成功，准备流媒体播放',
            'session_id': session_id,
            'video_path': video_filename,
            'status': 'ready'
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ 视频处理出错: {str(e)}")
        return jsonify({'error': f'视频处理失败: {str(e)}', 'success': False}), 500

@app.route('/api/video/stream/<session_id>')
def video_stream(session_id):
    """实时视频检测流 - Server-Sent Events"""
    if model is None:
        return "模型未加载", 500
    
    # 查找对应的视频文件
    video_filename = None
    upload_dir = app.config['UPLOAD_FOLDER']
    
    for filename in os.listdir(upload_dir):
        if filename.startswith(session_id):
            video_filename = filename
            break
    
    if not video_filename:
        return "视频文件不存在", 404
    
    video_path = os.path.join(upload_dir, video_filename)
    print(f"🎬 开始流媒体检测: {video_path}")
    
    def event_stream():
        try:
            for frame_data in generate_video_stream(video_path):
                yield frame_data
        except Exception as e:
            print(f"❌ 流媒体出错: {e}")
            yield f"data: {{\"error\": \"{str(e)}\"}}\n\n"
    
    return Response(
        event_stream(),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'Access-Control-Allow-Origin': '*'
        }
    )

@app.route('/api/video/progress/<session_id>')
def get_video_progress(session_id):
    """获取视频处理进度"""
    global video_processing_status
    
    if video_processing_status['session_id'] != session_id:
        return jsonify({'error': '无效的会话ID', 'success': False}), 400
    
    progress = 0
    if video_processing_status['total_frames'] > 0:
        progress = (video_processing_status['current_frame'] / video_processing_status['total_frames']) * 100
    
    return jsonify({
        'success': True,
        'active': video_processing_status['active'],
        'progress': progress,
        'current_frame': video_processing_status['current_frame'],
        'total_frames': video_processing_status['total_frames'],
        'fps': video_processing_status['fps']
    })

@app.route('/api/video/frame/<session_id>/<int:frame_number>')
def get_video_frame(session_id, frame_number):
    """获取处理后的视频帧"""
    frames_dir = os.path.join(app.config['UPLOAD_FOLDER'], f'frames_{session_id}')
    frame_filename = f'frame_{frame_number:06d}.jpg'
    frame_path = os.path.join(frames_dir, frame_filename)
    
    print(f"请求帧: {session_id}, 帧号: {frame_number}, 文件: {frame_filename}")
    print(f"帧路径: {frame_path}")
    print(f"文件存在: {os.path.exists(frame_path)}")
    
    if not os.path.exists(frame_path):
        print(f"帧文件不存在: {frame_path}")
        return "帧不存在", 404
    
    # 检查文件大小
    file_size = os.path.getsize(frame_path)
    print(f"帧文件大小: {file_size} bytes")
    
    if file_size == 0:
        print(f"帧文件为空: {frame_path}")
        return "帧文件为空", 404
    
    return send_from_directory(frames_dir, frame_filename)

@app.route('/api/stream/start', methods=['POST'])
def start_stream():
    """启动实时视频流检测"""
    try:
        data = request.get_json()
        source = data.get('source', 'unknown')
        
        if source == 'device':
            # 垃圾桶设备连接逻辑（预留）
            return jsonify({
                'success': True,
                'message': '设备连接成功',
                'status': 'connected',
                'note': '垃圾桶设备接口已预留，等待硬件就绪'
            })
        else:
            return jsonify({
                'success': False,
                'message': '未知的数据源类型',
                'status': 'error'
            })
            
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'启动失败: {str(e)}',
            'status': 'error'
        })

@app.route('/api/stream/stop', methods=['POST'])
def stop_stream():
    """停止实时视频流检测"""
    global video_processing_status
    video_processing_status['active'] = False
    
    return jsonify({
        'success': True,
        'message': '实时检测已停止',
        'status': 'stopped'
    })

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """提供上传文件的访问"""
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return "文件不存在", 404
    
    # 检查文件大小
    file_size = os.path.getsize(file_path)
    print(f"📁 访问文件: {filename}, 大小: {file_size} bytes")
    
    if file_size == 0:
        print(f"⚠️  文件大小为0: {filename}")
        return "文件为空", 400
    
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/static/<path:filename>')
def static_files(filename):
    """提供静态文件"""
    return send_from_directory(STATIC_FOLDER, filename)

# 应用启动时自动加载模型
def initialize_app():
    """初始化应用和模型"""
    print("🚀 初始化垃圾识别网页应用...")
    print(f"📁 模型路径: {MODEL_PATH}")
    print(f"📁 上传目录: {UPLOAD_FOLDER}")
    
    # 加载模型
    success = load_model()
    if success:
        print("🎉 模型加载成功，应用准备就绪!")
    else:
        print("❌ 模型加载失败，请检查模型路径")
        print("💡 提示: 请确保模型文件存在于指定路径")
    
    return success

# 创建应用时立即初始化
initialize_app()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
