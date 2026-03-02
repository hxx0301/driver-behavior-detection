import time
import threading
import pygame
import cv2
import numpy as np
from datetime import datetime


class AlertSystem:
    def __init__(self, config):
        self.config = config
        self.alert_history = []
        self.current_behavior = None
        self.behavior_start_time = None
        self.is_alerting = False

        # 初始化声音系统
        if config['sound_alert']:
            pygame.mixer.init()
            self._load_sounds()

    def _load_sounds(self):
        """加载告警声音"""
        # 可以添加不同的告警声音
        self.sounds = {
            'warning': None,  # 实际使用时加载声音文件
            'critical': None
        }

    def check_behavior(self, behavior_class, confidence, behavior_name):
        """检查是否需要告警"""
        current_time = time.time()

        # 如果检测到异常行为
        if behavior_class != 0 and confidence > self.config['confidence_threshold']:
            if behavior_class == self.current_behavior:
                # 持续检测
                duration = current_time - self.behavior_start_time
                if duration >= self.config['alert_duration'] and not self.is_alerting:
                    self.trigger_alert(behavior_name, duration)
            else:
                # 新的行为
                self.current_behavior = behavior_class
                self.behavior_start_time = current_time
                self.is_alerting = False
        else:
            # 恢复正常
            self.current_behavior = None
            self.behavior_start_time = None
            self.is_alerting = False

    def trigger_alert(self, behavior_name, duration):
        """触发告警"""
        self.is_alerting = True

        # 记录告警
        alert_record = {
            'timestamp': datetime.now(),
            'behavior': behavior_name,
            'duration': duration
        }
        self.alert_history.append(alert_record)

        # 声音告警
        if self.config['sound_alert']:
            self._play_alert_sound()

        # 视觉告警
        if self.config['visual_alert']:
            self._show_visual_alert(behavior_name)

    def _play_alert_sound(self):
        """播放告警声音"""

        def play_sound():
            # 使用pygame播放声音
            # pygame.mixer.Sound.play(self.sounds['warning'])
            pass

        threading.Thread(target=play_sound).start()

    def _show_visual_alert(self, behavior_name):
        """显示视觉告警（在视频帧上绘制）"""

        def draw_alert(frame):
            # 在帧上绘制红色警告框
            cv2.putText(frame, f"WARNING: {behavior_name}",
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 255), 2)

            # 添加红色闪烁边框
            if int(time.time() * 2) % 2:
                cv2.rectangle(frame, (0, 0),
                              (frame.shape[1], frame.shape[0]),
                              (0, 0, 255), 10)

            return frame

        return draw_alert

    def get_alert_statistics(self):
        """获取告警统计信息"""
        from collections import Counter

        behaviors = [record['behavior'] for record in self.alert_history]
        return Counter(behaviors)