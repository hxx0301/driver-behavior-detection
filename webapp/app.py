"""
Web应用主模块
"""

from flask import Flask, render_template, jsonify, request, Response
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import cv2
import base64
import json
import threading
import time
from pathlib import Path

from config import CONFIG, BEHAVIOR_CLASSES, BEHAVIOR_NAMES_CN
from inference.real_time_detection import RealTimeDetector
from models import load_model, list_available_models
from utils.alert_system import AlertSystem


def create_app():
    """创建Flask应用"""
    app = Flask(__name__)
    app.config['SECRET_KEY'] = CONFIG['api']['secret_key']

    # 启用CORS
    CORS(app, origins=CONFIG['api']['cors_origins'])

    # 初始化SocketIO
    socketio = SocketIO(app, cors_allowed_origins="*")

    # 全局变量
    detector = None
    detection_thread = None
    is_detecting = False

    # ==================== 路由 ====================

    @app.route('/')
    def index():
        """首页"""
        return render_template('index.html')

    @app.route('/dashboard')
    def dashboard():
        """仪表盘"""
        return render_template('dashboard.html')

    @app.route('/statistics')
    def statistics():
        """统计页面"""
        return render_template('statistics.html')

    @app.route('/api/status')
    def api_status():
        """API状态"""
        return jsonify({
            'status': 'online',
            'version': '1.0.0',
            'detecting': is_detecting
        })

    @app.route('/api/models')
    def api_models():
        """获取模型列表"""
        models = []
        models_dir = Path('models')
        for model_file in models_dir.glob('*.pth'):
            models.append({
                'name': model_file.name,
                'size': model_file.stat().st_size,
                'path': str(model_file)
            })
        return jsonify(models)

    @app.route('/api/start', methods=['POST'])
    def api_start():
        """开始检测"""
        global detector, detection_thread, is_detecting

        if is_detecting:
            return jsonify({'error': 'Already detecting'}), 400

        data = request.json or {}
        model_path = data.get('model')
        source = data.get('source', 0)

        try:
            # 转换为整数如果是数字字符串
            if isinstance(source, str) and source.isdigit():
                source = int(source)

            # 创建检测器
            detector = RealTimeDetector(
                model_path=model_path,
                display=False  # Web模式下不显示窗口
            )

            # 启动检测线程
            is_detecting = True
            detection_thread = threading.Thread(
                target=run_detection,
                args=(detector, source, socketio)
            )
            detection_thread.daemon = True
            detection_thread.start()

            return jsonify({'status': 'started'})

        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/stop', methods=['POST'])
    def api_stop():
        """停止检测"""
        global is_detecting
        is_detecting = False
        return jsonify({'status': 'stopped'})

    @app.route('/api/alert_stats')
    def api_alert_stats():
        """获取告警统计"""
        global detector
        if detector and detector.alert_system:
            stats = detector.alert_system.get_statistics()
            return jsonify(stats)
        return jsonify({})

    @app.route('/api/behavior_classes')
    def api_behavior_classes():
        """获取行为类别"""
        return jsonify({
            'classes': BEHAVIOR_CLASSES,
            'names_cn': BEHAVIOR_NAMES_CN
        })

    # ==================== SocketIO事件 ====================

    @socketio.on('connect')
    def handle_connect():
        """客户端连接"""
        emit('connected', {'data': 'Connected to server'})

    @socketio.on('disconnect')
    def handle_disconnect():
        """客户端断开连接"""
        pass

    @socketio.on('start_detection')
    def handle_start_detection(data):
        """开始检测"""
        global detector, detection_thread, is_detecting

        if is_detecting:
            emit('error', {'message': 'Already detecting'})
            return

        model_path = data.get('model')
        source = data.get('source', 0)

        try:
            detector = RealTimeDetector(
                model_path=model_path,
                display=False
            )

            is_detecting = True
            detection_thread = threading.Thread(
                target=run_detection,
                args=(detector, source, socketio)
            )
            detection_thread.daemon = True
            detection_thread.start()

            emit('detection_started', {'status': 'started'})

        except Exception as e:
            emit('error', {'message': str(e)})

    @socketio.on('stop_detection')
    def handle_stop_detection():
        """停止检测"""
        global is_detecting
        is_detecting = False
        emit('detection_stopped', {'status': 'stopped'})

    return app, socketio


def run_detection(detector, source, socketio):
    """运行检测线程"""
    # 初始化视频捕获
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG['camera']['frame_width'])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG['camera']['frame_height'])

    frame_count = 0
    fps = 0
    fps_update_time = time.time()

    while is_detecting:
        ret, frame = cap.read()
        if not ret:
            break

        # 检测
        predicted_class, confidence = detector.detect(frame)

        # 计算FPS
        frame_count += 1
        if frame_count % 30 == 0:
            current_time = time.time()
            fps = 30 / (current_time - fps_update_time)
            fps_update_time = current_time

        # 处理检测结果
        if predicted_class is not None:
            behavior_name = BEHAVIOR_CLASSES[predicted_class]
            detector.alert_system.check_behavior(
                predicted_class, confidence, behavior_name
            )

            # 发送检测结果
            socketio.emit('detection_result', {
                'frame': frame_to_base64(frame),
                'behavior': behavior_name,
                'behavior_cn': BEHAVIOR_NAMES_CN.get(behavior_name, behavior_name),
                'confidence': confidence,
                'alert': detector.alert_system.is_alerting,
                'fps': fps
            })

        # 控制帧率
        time.sleep(1.0 / CONFIG['camera']['fps'])

    cap.release()


def frame_to_base64(frame):
    """将帧转换为base64编码"""
    _, buffer = cv2.imencode('.jpg', frame)
    return base64.b64encode(buffer).decode('utf-8')


# 创建应用实例
app, socketio = create_app()

if __name__ == '__main__':
    socketio.run(
        app,
        host=CONFIG['api']['host'],
        port=CONFIG['api']['port'],
        debug=CONFIG['api']['debug']
    )