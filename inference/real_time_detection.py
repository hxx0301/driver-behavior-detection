"""
实时检测模块
"""

import cv2
import torch
import numpy as np
from collections import deque
import time
from pathlib import Path
from typing import Optional, Tuple, List
import threading

from models import load_model
from utils.video_processor import VideoProcessor
from utils.alert_system import AlertSystem
from utils.visualization import Visualizer
from config import CONFIG, BEHAVIOR_CLASSES


class RealTimeDetector:
    """实时检测器"""

    def __init__(self,
                 model_path: Optional[str] = None,
                 model_type: str = 'best',
                 save_video: bool = False,
                 display: bool = True):
        """
        初始化实时检测器
        Args:
            model_path: 模型文件路径
            model_type: 模型类型
            save_video: 是否保存视频
            display: 是否显示窗口
        """
        self.config = CONFIG
        self.device = torch.device(self.config['model']['device'])

        # 加载模型
        print("Loading model...")
        self.model = load_model(model_path, model_type, self.device)
        self.sequence_length = self.config['model']['sequence_length']

        # 帧缓冲区
        self.frame_buffer = deque(maxlen=self.sequence_length)

        # 初始化告警系统
        self.alert_system = AlertSystem(self.config['alert'])

        # 初始化可视化工具
        self.visualizer = Visualizer(BEHAVIOR_CLASSES)

        # 视频处理器
        self.video_processor = None

        # 视频录制
        self.save_video = save_video
        self.video_writer = None

        # 显示设置
        self.display = display

        # 性能监控
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()

        # 检测历史
        self.detection_history = []

        print(f"✓ Detector initialized on {self.device}")

    def preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """预处理帧"""
        # 调整大小
        frame = cv2.resize(frame, self.config['model']['input_size'])

        # BGR转RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 归一化
        frame = frame.astype(np.float32) / 255.0
        frame = (frame - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]

        # 转换为张量
        frame = torch.from_numpy(frame).permute(2, 0, 1).float()

        return frame

    def detect(self, frame: np.ndarray) -> Tuple[Optional[int], Optional[float]]:
        """检测单帧"""
        # 预处理
        processed_frame = self.preprocess_frame(frame)

        # 添加到缓冲区
        self.frame_buffer.append(processed_frame)

        # 如果缓冲区已满，进行预测
        if len(self.frame_buffer) == self.sequence_length:
            # 构建输入序列
            sequence = torch.stack(list(self.frame_buffer))
            sequence = sequence.unsqueeze(0).to(self.device)

            # 预测
            predicted_class, probabilities, confidence = self.model.predict_behavior(sequence)

            # 记录检测历史
            self.detection_history.append({
                'timestamp': time.time(),
                'class': predicted_class,
                'behavior': BEHAVIOR_CLASSES[predicted_class],
                'confidence': confidence
            })

            return predicted_class, confidence

        return None, None

    def run(self, source=0):
        """运行实时检测"""
        # 初始化视频处理器
        self.video_processor = VideoProcessor(
            source=source,
            width=self.config['camera']['frame_width'],
            height=self.config['camera']['frame_height'],
            fps=self.config['camera']['fps'],
            buffer_size=self.config['camera']['buffer_size']
        )

        if not self.video_processor.start():
            print("Failed to start video capture")
            return

        print(f"\n✓ Detection started (Press 'q' to quit)")
        print(f"  FPS: {self.config['camera']['fps']}")
        print(f"  Resolution: {self.config['camera']['frame_width']}x{self.config['camera']['frame_height']}")

        # 初始化视频录制
        if self.save_video:
            from utils.video_processor import VideoRecorder
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            video_path = self.config['video']['save_path'] / f'detection_{timestamp}.mp4'
            self.video_recorder = VideoRecorder(
                str(video_path),
                fps=self.config['video']['save_fps'],
                resolution=self.config['video']['save_resolution']
            )
            self.video_recorder.start()
            print(f"  Recording to: {video_path}")

        try:
            while True:
                # 获取帧
                frame_obj = self.video_processor.get_frame()
                if frame_obj is None:
                    time.sleep(0.01)
                    continue

                frame = frame_obj.data.copy()

                # 检测
                predicted_class, confidence = self.detect(frame)

                # 更新FPS
                self.frame_count += 1
                if self.frame_count % 30 == 0:
                    end_time = time.time()
                    self.fps = 30 / (end_time - self.start_time)
                    self.start_time = end_time

                # 处理检测结果
                if predicted_class is not None:
                    behavior_name = BEHAVIOR_CLASSES[predicted_class]

                    # 检查告警
                    self.alert_system.check_behavior(
                        predicted_class, confidence, behavior_name
                    )

                    # 在帧上绘制结果
                    frame = self.visualizer.draw_behavior_info(
                        frame, behavior_name, confidence,
                        is_alert=self.alert_system.is_alerting
                    )

                    # 绘制概率条
                    # frame = self.visualizer.draw_probability_bars(frame, probabilities)

                # 绘制FPS
                cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # 绘制告警状态
                if self.alert_system.is_alerting:
                    frame = self.alert_system.get_visual_alert(frame, behavior_name)

                # 录制视频
                if self.save_video and hasattr(self, 'video_recorder'):
                    self.video_recorder.write_frame(frame)

                # 显示帧
                if self.display:
                    cv2.imshow('Driver Behavior Detection', frame)

                    # 按'q'退出
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

        except KeyboardInterrupt:
            print("\n\nStopping detection...")
        finally:
            self.cleanup()

    def cleanup(self):
        """清理资源"""
        if self.video_processor:
            self.video_processor.stop()

        if hasattr(self, 'video_recorder'):
            self.video_recorder.stop()

        cv2.destroyAllWindows()

        # 打印统计信息
        print("\n" + "=" * 60)
        print("Detection Statistics:")
        print("=" * 60)
        print(f"Total frames processed: {self.frame_count}")
        print(f"Average FPS: {self.fps:.1f}")

        # 告警统计
        alert_stats = self.alert_system.get_statistics()
        if alert_stats['total_alerts'] > 0:
            print(f"\nAlerts triggered: {alert_stats['total_alerts']}")
            print("By behavior:")
            for behavior, count in alert_stats['by_behavior'].items():
                print(f"  {behavior}: {count}")