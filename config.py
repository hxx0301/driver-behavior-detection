#!/usr/bin/env python3
"""
驾驶行为检测系统完整配置文件
包含所有系统配置参数
"""

import torch
import os
from pathlib import Path
from datetime import datetime
import multiprocessing

# ==================== 基础路径配置 ====================
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
LOGS_DIR = BASE_DIR / 'logs'
ASSETS_DIR = BASE_DIR / 'assets'
RECORDINGS_DIR = BASE_DIR / 'recordings'
CACHE_DIR = BASE_DIR / 'cache'
CONFIGS_DIR = BASE_DIR / 'configs'

# 创建所有必要的目录
for dir_path in [DATA_DIR, MODELS_DIR, LOGS_DIR, ASSETS_DIR,
                 RECORDINGS_DIR, CACHE_DIR, CONFIGS_DIR]:
    dir_path.mkdir(exist_ok=True, parents=True)

# 创建子目录
(DATA_DIR / 'raw').mkdir(exist_ok=True)
(DATA_DIR / 'processed').mkdir(exist_ok=True)
(DATA_DIR / 'augmented').mkdir(exist_ok=True)
(LOGS_DIR / 'tensorboard').mkdir(exist_ok=True)
(LOGS_DIR / 'alerts').mkdir(exist_ok=True)
(MODELS_DIR / 'checkpoints').mkdir(exist_ok=True)
(MODELS_DIR / 'converted').mkdir(exist_ok=True)
(ASSETS_DIR / 'sounds').mkdir(exist_ok=True)
(ASSETS_DIR / 'images').mkdir(exist_ok=True)

# ==================== 系统配置 ====================
SYSTEM_CONFIG = {
    # 设备配置
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'gpu_ids': [0] if torch.cuda.is_available() else [],  # 使用的GPU ID列表
    'num_workers': min(multiprocessing.cpu_count(), 8),  # 数据加载工作进程数
    'pin_memory': True,  # 是否锁定内存（加速GPU传输）
    'non_blocking': True,  # 是否使用非阻塞传输

    # 内存管理
    'max_memory_usage': 0.8,  # 最大内存使用率 (80%)
    'gpu_memory_fraction': 0.9,  # GPU内存使用比例
    'cpu_threads': multiprocessing.cpu_count(),  # CPU线程数
    'memory_cleanup_interval': 10,  # 内存清理间隔（秒）

    # 性能优化
    'use_amp': True,  # 使用自动混合精度
    'use_xla': False,  # 使用XLA加速
    'use_compile': False,  # 使用PyTorch 2.0编译
    'benchmark_mode': False,  # 基准测试模式
    'profile_mode': False,  # 性能分析模式
    'deterministic': True,  # 确定性运算
    'seed': 42,  # 随机种子

    # 分布式训练
    'distributed': False,
    'world_size': 1,
    'dist_url': 'env://',
    'dist_backend': 'nccl',

    # 缓存配置
    'cache_enabled': True,
    'cache_size': 10 * 1024 * 1024 * 1024,  # 10GB
    'cache_dir': str(CACHE_DIR),

    # 日志级别
    'log_level': 'INFO',
    'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
}

# ==================== 模型配置 ====================
MODEL_CONFIG = {
    # 基本配置
    'name': 'DriverBehaviorResNet',
    'version': '1.0.0',
    'description': 'Driver Behavior Detection Model',

    # 骨干网络配置
    'backbone': 'resnet50',
    # 可选: 'resnet50', 'resnet101', 'resnet152', 'mobilenetv3', 'efficientnet', 'densenet', 'convnext'
    'pretrained': True,  # 使用预训练权重
    'pretrained_path': None,  # 自定义预训练权重路径
    'freeze_backbone': False,  # 冻结骨干网络
    'freeze_bn': False,  # 冻结BN层

    # 输入配置
    'num_classes': 10,  # 行为类别数
    'sequence_length': 16,  # 输入序列长度
    'input_size': (224, 224),  # 输入图像大小
    'input_channels': 3,  # 输入通道数
    'frame_stride': 1,  # 帧采样步长

    # 特征提取配置
    'feature_dim': 2048,  # 特征维度
    'use_spatial_attention': True,  # 使用空间注意力
    'use_channel_attention': False,  # 使用通道注意力

    # LSTM配置
    'hidden_size': 512,  # LSTM隐藏层大小
    'num_lstm_layers': 2,  # LSTM层数
    'lstm_dropout': 0.3,  # LSTM dropout率
    'bidirectional': True,  # 双向LSTM
    'lstm_bias': True,  # 使用偏置

    # 注意力配置
    'use_temporal_attention': True,  # 使用时序注意力
    'attention_heads': 8,  # 注意力头数
    'attention_dropout': 0.1,  # 注意力dropout
    'attention_type': 'multihead',  # 注意力类型: 'multihead', 'bahdanau', 'luong'

    # 特征融合配置
    'feature_fusion': 'concat',  # 特征融合方式: 'concat', 'add', 'attention', 'gated'
    'fusion_dropout': 0.3,  # 融合层dropout

    # 分类头配置
    'classifier_layers': [512, 256, 128],  # 分类器隐藏层维度
    'classifier_dropout': 0.3,  # 分类器dropout
    'use_aux_classifier': True,  # 使用辅助分类器
    'aux_weight': 0.3,  # 辅助损失权重

    # 模型保存配置
    'save_format': 'pth',  # 保存格式: 'pth', 'onnx', 'torchscript'
    'save_optimizer': True,  # 保存优化器状态
    'save_scheduler': True,  # 保存调度器状态
    'save_metrics': True,  # 保存指标
}

# ==================== 训练配置 ====================
TRAIN_CONFIG = {
    # 数据配置
    'batch_size': 32,
    'val_batch_size': 64,
    'epochs': 100,
    'start_epoch': 0,

    # 优化器配置
    'optimizer': 'adamw',  # 可选: 'sgd', 'adam', 'adamw', 'rmsprop', 'radam'
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'momentum': 0.9,
    'betas': (0.9, 0.999),  # Adam betas
    'eps': 1e-8,  # Adam epsilon

    # 学习率调度器
    'lr_scheduler': 'cosine',  # 可选: 'step', 'cosine', 'plateau', 'onecycle', 'linear'
    'lr_step_size': 30,  # StepLR步长
    'lr_gamma': 0.1,  # StepLR衰减因子
    'lr_min': 1e-6,  # 最小学习率
    'lr_warmup_epochs': 5,  # 预热轮数
    'lr_warmup_factor': 0.1,  # 预热初始因子
    'lr_warmup_method': 'linear',  # 预热方式: 'linear', 'constant'

    # 早停配置
    'early_stopping': True,
    'early_stopping_patience': 15,
    'early_stopping_min_delta': 0.001,
    'early_stopping_mode': 'max',  # 'min' 或 'max'

    # 梯度配置
    'gradient_clip': 1.0,  # 梯度裁剪阈值
    'gradient_clip_type': 'norm',  # 裁剪类型: 'norm', 'value'
    'gradient_accumulation_steps': 1,  # 梯度累积步数
    'max_grad_norm': 1.0,  # 最大梯度范数

    # 损失函数配置
    'loss': 'combined',  # 损失函数类型: 'ce', 'focal', 'label_smoothing', 'combined'
    'focal_gamma': 2.0,  # Focal Loss gamma
    'focal_alpha': None,  # Focal Loss alpha
    'label_smoothing': 0.1,  # 标签平滑系数

    # 数据分割
    'train_val_split': 0.8,  # 训练集比例
    'train_split': 0.7,  # 训练集比例
    'val_split': 0.15,  # 验证集比例
    'test_split': 0.15,  # 测试集比例
    'cross_validation_folds': 5,  # 交叉验证折数

    # 训练策略
    'mixup': True,  # 使用MixUp
    'mixup_alpha': 0.2,  # MixUp alpha
    'cutmix': True,  # 使用CutMix
    'cutmix_alpha': 1.0,  # CutMix alpha
    'label_smoothing': 0.1,  # 标签平滑

    # 验证配置
    'val_frequency': 1,  # 验证频率（epoch）
    'val_metric': 'accuracy',  # 验证指标
    'val_metrics': ['accuracy', 'precision', 'recall', 'f1'],  # 验证指标列表

    # 检查点配置
    'save_frequency': 5,  # 保存频率（epoch）
    'max_checkpoints': 5,  # 最大检查点数量
    'save_best': True,  # 保存最佳模型
    'save_last': True,  # 保存最后模型

    # 恢复训练
    'resume': None,  # 恢复训练检查点路径
    'auto_resume': False,  # 自动恢复最新检查点

    # 日志配置
    'log_frequency': 10,  # 日志频率（batch）
    'tensorboard': True,  # 使用TensorBoard
    'wandb': False,  # 使用Weights & Biases
    'wandb_project': 'driver-behavior-detection',
    'wandb_entity': None,
}

# ==================== 数据增强配置 ====================
AUGMENTATION_CONFIG = {
    # 训练增强
    'train': {
        'enabled': True,

        # 几何变换
        'random_horizontal_flip': True,
        'random_horizontal_flip_prob': 0.5,
        'random_vertical_flip': False,
        'random_vertical_flip_prob': 0.0,
        'random_rotation': 15,  # 旋转角度范围
        'random_rotation_prob': 0.5,
        'random_affine': True,
        'random_affine_degrees': 10,
        'random_affine_translate': 0.1,
        'random_affine_scale': (0.9, 1.1),
        'random_perspective': True,
        'random_perspective_scale': 0.1,

        # 颜色变换
        'random_brightness_contrast': True,
        'brightness_limit': 0.2,
        'contrast_limit': 0.2,
        'random_gamma': True,
        'gamma_limit': (80, 120),
        'random_hue_saturation': True,
        'hue_limit': 20,
        'saturation_limit': 30,
        'random_rgb_shift': True,
        'rgb_shift_limit': 20,
        'random_channel_shuffle': False,

        # 噪声和模糊
        'gaussian_noise': True,
        'noise_var_limit': (10.0, 50.0),
        'gaussian_blur': True,
        'blur_limit': (3, 7),
        'median_blur': False,
        'motion_blur': True,
        'motion_blur_limit': 7,
        'random_fog': False,
        'random_rain': False,
        'random_snow': False,

        # 遮挡
        'cutout': True,
        'cutout_holes': 8,
        'cutout_size': 32,
        'coarse_dropout': True,
        'coarse_dropout_holes': 8,
        'coarse_dropout_height': 32,
        'coarse_dropout_width': 32,
        'coarse_dropout_fill': 0,

        # 高级增强
        'mixup_alpha': 0.2,
        'cutmix_alpha': 1.0,
        'auto_augment': 'rand-m9-mstd0.5',  # 自动增强策略
        'randaugment': True,
        'randaugment_n': 2,  # 增强操作数量
        'randaugment_m': 9,  # 增强强度

        # 标准化
        'normalize': True,
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
    },

    # 验证增强
    'val': {
        'enabled': False,
        'resize': True,
        'center_crop': False,
        'normalize': True,
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
    },

    # 测试增强
    'test': {
        'enabled': False,
        'resize': True,
        'center_crop': False,
        'normalize': True,
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225],
    },
}

# ==================== 行为类别配置 ====================
# 行为类别（英文）
BEHAVIOR_CLASSES = [
    'safe_driving',  # 安全驾驶 (c0)
    'texting_right',  # 右手发短信 (c1)
    'texting_left',  # 左手发短信 (c2)
    'talking_phone_right',  # 右手打电话 (c3)
    'talking_phone_left',  # 左手打电话 (c4)
    'operating_radio',  # 操作收音机 (c5)
    'drinking',  # 喝水 (c6)
    'reaching_behind',  # 向后伸手 (c7)
    'hair_and_makeup',  # 整理仪容 (c8)
    'talking_to_passenger'  # 与乘客交谈 (c9)
]

# 行为类别ID到名称的映射
CLASS_TO_NAME = {i: name for i, name in enumerate(BEHAVIOR_CLASSES)}

# 行为类别名称到ID的映射
NAME_TO_CLASS = {name: i for i, name in enumerate(BEHAVIOR_CLASSES)}

# 行为类别对应的中文名称
BEHAVIOR_NAMES_CN = {
    'safe_driving': '安全驾驶',
    'texting_right': '右手发短信',
    'texting_left': '左手发短信',
    'talking_phone_right': '右手打电话',
    'talking_phone_left': '左手打电话',
    'operating_radio': '操作收音机',
    'drinking': '喝水',
    'reaching_behind': '向后伸手',
    'hair_and_makeup': '整理仪容',
    'talking_to_passenger': '与乘客交谈'
}

# 行为类别对应的中文短名称
BEHAVIOR_SHORT_CN = {
    'safe_driving': '安全',
    'texting_right': '发短信(右)',
    'texting_left': '发短信(左)',
    'talking_phone_right': '打电话(右)',
    'talking_phone_left': '打电话(左)',
    'operating_radio': '操作收音机',
    'drinking': '喝水',
    'reaching_behind': '伸手',
    'hair_and_makeup': '整理仪容',
    'talking_to_passenger': '交谈'
}

# 行为严重程度 (0-10, 越高越危险)
BEHAVIOR_SEVERITY = {
    'safe_driving': 0,
    'texting_right': 7,
    'texting_left': 7,
    'talking_phone_right': 5,
    'talking_phone_left': 5,
    'operating_radio': 4,
    'drinking': 6,
    'reaching_behind': 8,
    'hair_and_makeup': 3,
    'talking_to_passenger': 2
}

# 行为颜色映射（用于可视化）
BEHAVIOR_COLORS = {
    'safe_driving': '#00ff00',  # 绿色
    'texting_right': '#ff0000',  # 红色
    'texting_left': '#ff0000',  # 红色
    'talking_phone_right': '#ff6600',  # 橙色
    'talking_phone_left': '#ff6600',  # 橙色
    'operating_radio': '#ffff00',  # 黄色
    'drinking': '#ff00ff',  # 紫色
    'reaching_behind': '#ff0000',  # 红色
    'hair_and_makeup': '#00ffff',  # 青色
    'talking_to_passenger': '#0000ff'  # 蓝色
}

# 告警级别
ALERT_LEVELS = {
    'safe_driving': 'none',
    'texting_right': 'high',
    'texting_left': 'high',
    'talking_phone_right': 'medium',
    'talking_phone_left': 'medium',
    'operating_radio': 'low',
    'drinking': 'medium',
    'reaching_behind': 'high',
    'hair_and_makeup': 'low',
    'talking_to_passenger': 'low'
}

# ==================== 告警配置 ====================
ALERT_CONFIG = {
    # 基本配置
    'enabled': True,
    'confidence_threshold': 0.7,  # 置信度阈值
    'alert_duration': 3,  # 持续检测秒数才告警
    'cooldown_period': 5,  # 告警后冷却时间(秒)
    'severity_threshold': 5,  # 严重程度阈值

    # 告警方式
    'sound_alert': True,
    'visual_alert': True,
    'log_alerts': True,
    'save_screenshots': True,  # 告警时保存截图
    'screenshot_dir': str(RECORDINGS_DIR / 'alerts'),

    # 告警声音
    'alert_sound_path': str(ASSETS_DIR / 'sounds' / 'alert.wav'),
    'critical_sound_path': str(ASSETS_DIR / 'sounds' / 'critical.wav'),
    'sound_volume': 0.7,  # 音量 (0-1)
    'sound_repeat': 3,  # 重复次数
    'sound_repeat_delay': 0.5,  # 重复延迟(秒)

    # 视觉告警
    'visual_alert_color': [0, 0, 255],  # BGR红色
    'visual_alert_thickness': 5,  # 边框厚度
    'visual_alert_blink': True,  # 闪烁效果
    'visual_alert_blink_rate': 2,  # 闪烁频率(Hz)

    # 通知方式
    'notification_methods': ['sound', 'visual', 'log'],  # 可选: 'sound', 'visual', 'log', 'email', 'sms', 'telegram'

    # 邮件通知
    'email_config': {
        'enabled': False,
        'smtp_server': 'smtp.gmail.com',
        'smtp_port': 587,
        'use_tls': True,
        'username': None,
        'password': None,
        'sender': 'alert@example.com',
        'recipients': ['driver@example.com'],
        'subject_prefix': '[驾驶行为告警]',
    },

    # Telegram通知
    'telegram_config': {
        'enabled': False,
        'bot_token': None,
        'chat_id': None,
    },

    # 短信通知 (使用Twilio)
    'sms_config': {
        'enabled': False,
        'account_sid': None,
        'auth_token': None,
        'from_number': None,
        'to_numbers': [],
    },

    # 告警历史
    'max_history_size': 1000,  # 最大历史记录数
    'history_file': str(LOGS_DIR / 'alerts' / 'alert_history.json'),

    # 告警规则
    'rules': {
        'texting_right': {'threshold': 0.7, 'duration': 2},
        'texting_left': {'threshold': 0.7, 'duration': 2},
        'talking_phone_right': {'threshold': 0.8, 'duration': 3},
        'talking_phone_left': {'threshold': 0.8, 'duration': 3},
        'reaching_behind': {'threshold': 0.6, 'duration': 1},
    }
}

# ==================== 摄像头配置 ====================
CAMERA_CONFIG = {
    # 基本配置
    'source': 0,  # 0为默认摄像头，也可以是视频文件路径或RTSP URL
    'fps': 30,  # 目标帧率
    'frame_width': 640,  # 帧宽度
    'frame_height': 480,  # 帧高度
    'buffer_size': 64,  # 缓冲区大小
    'backend': 'cv2',  # 后端: 'cv2', 'gstreamer', 'ffmpeg', 'v4l2'

    # 自动重连
    'auto_reconnect': True,
    'reconnect_delay': 5,  # 重连延迟(秒)
    'max_reconnect_attempts': 3,
    'reconnect_backoff': True,  # 使用退避策略

    # 摄像头参数
    'brightness': -1,  # 亮度 (-1表示使用默认值)
    'contrast': -1,  # 对比度
    'saturation': -1,  # 饱和度
    'exposure': -1,  # 曝光
    'gain': -1,  # 增益
    'white_balance': -1,  # 白平衡

    # 视频文件配置
    'video_loop': False,  # 视频循环播放
    'video_start_time': 0,  # 视频开始时间(秒)
    'video_end_time': None,  # 视频结束时间(秒)

    # RTSP配置
    'rtsp_transport': 'tcp',  # RTSP传输协议: 'tcp', 'udp'
    'rtsp_timeout': 10,  # RTSP超时(秒)
    'rtsp_username': None,
    'rtsp_password': None,

    # 性能配置
    'skip_frames': 0,  # 跳帧数
    'process_every_n_frames': 1,  # 每N帧处理一次
    'max_fps': 30,  # 最大处理帧率

    # 多摄像头
    'multi_camera': False,
    'cameras': [],  # 多摄像头源列表
    'camera_switch_interval': 10,  # 摄像头切换间隔(秒)
}

# ==================== 视频处理配置 ====================
VIDEO_CONFIG = {
    # 录制配置
    'save_video': True,
    'save_path': str(RECORDINGS_DIR),
    'save_fps': 20,
    'save_resolution': (640, 480),
    'video_codec': 'mp4v',  # 视频编码: 'mp4v', 'avc1', 'h264'
    'video_quality': 23,  # 视频质量 (0-51, 越小质量越高)
    'save_annotated': True,  # 保存标注后的视频
    'save_raw': False,  # 保存原始视频

    # 分段录制
    'segment_duration': 300,  # 分段录制时长(秒)
    'segment_name_format': 'recording_%Y%m%d_%H%M%S_{segment:03d}.mp4',

    # 磁盘管理
    'max_disk_usage': 100,  # 最大磁盘使用(GB)
    'disk_cleanup_threshold': 0.9,  # 磁盘清理阈值 (达到90%时清理)
    'disk_cleanup_strategy': 'oldest',  # 清理策略: 'oldest', 'smallest'
    'disk_cleanup_keep': 10,  # 保留最近文件数

    # 视频处理
    'resize': True,
    'resize_method': 'cv2',  # 缩放方法: 'cv2', 'pil'
    'resize_interpolation': 'linear',  # 插值方法: 'linear', 'cubic', 'lanczos'

    # 帧处理
    'extract_frames': False,
    'frame_extraction_rate': 1,  # 帧提取率
    'frame_save_format': 'jpg',  # 帧保存格式: 'jpg', 'png'
    'frame_quality': 95,  # 帧质量 (jpg)

    # 水印
    'add_watermark': False,
    'watermark_text': 'Driver Behavior Detection',
    'watermark_position': 'bottom-right',  # 位置: 'top-left', 'top-right', 'bottom-left', 'bottom-right'
    'watermark_font_size': 20,
    'watermark_color': [255, 255, 255],
    'watermark_opacity': 0.5,

    # 时间戳
    'add_timestamp': True,
    'timestamp_format': '%Y-%m-%d %H:%M:%S',
    'timestamp_position': 'top-left',
    'timestamp_color': [255, 255, 255],
}

# ==================== 日志配置 ====================
LOG_CONFIG = {
    # 基本配置
    'log_level': 'INFO',
    'log_file': str(LOGS_DIR / 'app.log'),
    'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_date_format': '%Y-%m-%d %H:%M:%S',
    'log_max_bytes': 10 * 1024 * 1024,  # 10MB
    'log_backup_count': 5,

    # 控制台日志
    'console_log': True,
    'console_log_level': 'INFO',
    'console_log_format': '%(levelname)s: %(message)s',

    # 文件日志
    'file_log': True,
    'file_log_level': 'DEBUG',

    # JSON日志
    'json_log': False,
    'json_log_file': str(LOGS_DIR / 'logs.json'),

    # TensorBoard
    'tensorboard': True,
    'tensorboard_dir': str(LOGS_DIR / 'tensorboard'),
    'tensorboard_flush_secs': 30,

    # Weights & Biases
    'wandb': False,
    'wandb_project': 'driver-behavior-detection',
    'wandb_entity': None,
    'wandb_run_name': None,

    # 指标记录
    'metrics_file': str(LOGS_DIR / 'metrics.json'),
    'metrics_history_size': 1000,

    # 错误跟踪
    'error_tracking': True,
    'error_log_file': str(LOGS_DIR / 'errors.log'),

    # 性能分析
    'profiling': False,
    'profiler_dir': str(LOGS_DIR / 'profiler'),
    'profiler_schedule': 'wait,1,5,1',  # PyTorch profiler schedule
}

# ==================== API配置 ====================
API_CONFIG = {
    # 服务配置
    'host': '0.0.0.0',
    'port': 5000,
    'debug': False,
    'secret_key': 'your-secret-key-here-change-in-production',
    'environment': 'production',  # 'development', 'testing', 'production'

    # SSL配置
    'ssl_context': None,  # 可选: ('cert.pem', 'key.pem')
    'ssl_cert': None,
    'ssl_key': None,

    # CORS配置
    'cors_enabled': True,
    'cors_origins': ['*'],  # CORS设置
    'cors_methods': ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'],
    'cors_headers': ['Content-Type', 'Authorization'],

    # 速率限制
    'rate_limit_enabled': True,
    'rate_limit': '100 per minute',  # 速率限制
    'rate_limit_storage': 'memory',  # 存储方式: 'memory', 'redis'
    'rate_limit_redis_url': None,

    # WebSocket
    'websocket_enabled': True,
    'websocket_path': '/socket.io',
    'websocket_ping_interval': 25,
    'websocket_ping_timeout': 20,
    'websocket_max_http_buffer_size': 1024 * 1024,  # 1MB

    # 并发配置
    'max_connections': 10,  # 最大并发连接
    'max_workers': 4,  # 最大工作进程数
    'timeout': 30,  # 超时时间(秒)

    # 认证配置
    'auth_enabled': False,
    'auth_type': 'jwt',  # 'jwt', 'oauth', 'basic'
    'jwt_secret_key': None,
    'jwt_expiration': 3600,  # JWT过期时间(秒)
    'jwt_refresh_expiration': 86400,  # JWT刷新过期时间

    # API文档
    'api_docs': True,
    'api_docs_url': '/docs',
    'api_docs_title': '驾驶行为检测系统 API',
    'api_docs_version': '1.0.0',
}

# ==================== 模型评估指标 ====================
METRICS_CONFIG = {
    # 分类指标
    'topk': [1, 3, 5],  # Top-k准确率
    'average': 'macro',  # 平均方式: 'micro', 'macro', 'weighted'

    # 基本指标
    'accuracy': True,
    'precision': True,
    'recall': True,
    'f1': True,
    'specificity': True,
    'confusion_matrix': True,

    # 高级指标
    'per_class_accuracy': True,
    'per_class_precision': True,
    'per_class_recall': True,
    'per_class_f1': True,
    'roc_auc': True,
    'pr_auc': True,
    'kappa': True,
    'mcc': True,  # Matthews相关系数

    # 性能指标
    'inference_time': True,
    'throughput': True,  # 吞吐量 (帧/秒)
    'latency': True,  # 延迟 (毫秒)
    'memory_usage': True,
    'cpu_usage': True,
    'gpu_usage': True,

    # 模型复杂度
    'flops': True,  # 计算FLOPs
    'params_count': True,  # 参数量
    'model_size': True,  # 模型大小

    # 可视化
    'plot_roc': True,
    'plot_pr': True,
    'plot_confusion_matrix': True,
    'plot_feature_importance': False,

    # 保存配置
    'save_predictions': True,
    'save_probabilities': True,
    'save_embeddings': False,
    'predictions_file': str(LOGS_DIR / 'predictions.json'),
}

# ==================== 数据集配置 ====================
DATASET_CONFIG = {
    # 数据集名称
    'name': 'StateFarm',
    'version': '1.0',

    # 数据集路径
    'train_path': str(DATA_DIR / 'raw' / 'train'),
    'val_path': str(DATA_DIR / 'raw' / 'val'),
    'test_path': str(DATA_DIR / 'raw' / 'test'),
    'processed_path': str(DATA_DIR / 'processed'),

    # 数据格式
    'image_format': 'jpg',  # 图像格式
    'video_format': 'mp4',  # 视频格式
    'annotation_format': 'csv',  # 标注格式

    # 数据集统计
    'train_samples': 0,  # 训练样本数
    'val_samples': 0,  # 验证样本数
    'test_samples': 0,  # 测试样本数

    # 类别分布
    'class_distribution': {},  # 类别分布

    # 数据过滤
    'min_frames': 16,  # 最小帧数
    'max_frames': 1000,  # 最大帧数
    'min_resolution': (100, 100),  # 最小分辨率
    'max_resolution': (1920, 1080),  # 最大分辨率

    # 数据平衡
    'balance_classes': True,
    'balance_strategy': 'oversample',  # 'oversample', 'undersample', 'weighted'
    'balance_seed': 42,

    # 数据缓存
    'cache_data': True,
    'cache_size': 1000,  # 缓存样本数
    'cache_compression': True,
}

# ==================== 部署配置 ====================
DEPLOYMENT_CONFIG = {
    # 导出格式
    'export_formats': ['pth', 'onnx', 'torchscript', 'coreml', 'tflite'],

    # ONNX导出
    'onnx_opset': 11,
    'onnx_optimize': True,

    # TorchScript导出
    'torchscript_optimize': True,

    # CoreML导出
    'coreml_minimum_deployment_target': 'iOS13',
    'coreml_compute_precision': 'float16',

    # TFLite导出
    'tflite_quantization': 'int8',  # 'float16', 'int8'
    'tflite_representative_dataset_size': 100,

    # TensorRT导出
    'tensorrt_precision': 'fp16',  # 'fp32', 'fp16', 'int8'
    'tensorrt_workspace_size': 1 << 30,  # 1GB

    # 优化
    'optimize_for_inference': True,
    'fuse_conv_bn': True,
    'remove_dropout': True,

    # 压缩
    'compress_model': True,
    'compression_format': 'zip',

    # 部署目标
    'deployment_targets': ['server', 'mobile', 'edge', 'web'],

    # API部署
    'api_endpoint': '/predict',
    'batch_predict': False,
    'max_batch_size': 32,
}

# ==================== 监控配置 ====================
MONITORING_CONFIG = {
    # 系统监控
    'monitor_system': True,
    'monitor_interval': 60,  # 监控间隔(秒)

    # 性能监控
    'monitor_performance': True,
    'performance_thresholds': {
        'fps_min': 10,
        'latency_max': 200,  # 毫秒
        'cpu_max': 80,  # 百分比
        'memory_max': 80,  # 百分比
        'gpu_max': 80,  # 百分比
    },

    # 告警监控
    'monitor_alerts': True,
    'alert_rate_threshold': 10,  # 告警率阈值 (次/分钟)

    # 健康检查
    'health_check': True,
    'health_check_interval': 300,  # 健康检查间隔(秒)
    'health_check_endpoint': '/health',

    # 指标存储
    'store_metrics': True,
    'metrics_storage': 'influxdb',  # 'influxdb', 'prometheus', 'file'
    'influxdb_url': None,
    'influxdb_token': None,
    'influxdb_org': None,
    'influxdb_bucket': 'driver_behavior',

    # 报警
    'alerts_enabled': True,
    'alert_webhook': None,
    'alert_email': None,
}

# ==================== 导出所有配置 ====================
CONFIG = {
    'system': SYSTEM_CONFIG,
    'model': MODEL_CONFIG,
    'train': TRAIN_CONFIG,
    'augmentation': AUGMENTATION_CONFIG,
    'alert': ALERT_CONFIG,
    'camera': CAMERA_CONFIG,
    'video': VIDEO_CONFIG,
    'log': LOG_CONFIG,
    'api': API_CONFIG,
    'metrics': METRICS_CONFIG,
    'dataset': DATASET_CONFIG,
    'deployment': DEPLOYMENT_CONFIG,
    'monitoring': MONITORING_CONFIG,
    'behavior': {
        'classes': BEHAVIOR_CLASSES,
        'class_to_name': CLASS_TO_NAME,
        'name_to_class': NAME_TO_CLASS,
        'names_cn': BEHAVIOR_NAMES_CN,
        'short_cn': BEHAVIOR_SHORT_CN,
        'severity': BEHAVIOR_SEVERITY,
        'colors': BEHAVIOR_COLORS,
        'alert_levels': ALERT_LEVELS,
    }
}


# ==================== 配置工具函数 ====================

def get_config():
    """获取完整配置"""
    return CONFIG


def get_model_config():
    """获取模型配置"""
    return MODEL_CONFIG


def get_train_config():
    """获取训练配置"""
    return TRAIN_CONFIG


def get_alert_config():
    """获取告警配置"""
    return ALERT_CONFIG


def get_camera_config():
    """获取摄像头配置"""
    return CAMERA_CONFIG


def get_behavior_info():
    """获取行为信息"""
    return CONFIG['behavior']


def get_behavior_name(class_id, language='en'):
    """获取行为名称"""
    if language == 'en':
        return BEHAVIOR_CLASSES[class_id]
    elif language == 'cn':
        return BEHAVIOR_NAMES_CN.get(BEHAVIOR_CLASSES[class_id], '未知')
    elif language == 'short':
        return BEHAVIOR_SHORT_CN.get(BEHAVIOR_CLASSES[class_id], '未知')
    else:
        return BEHAVIOR_CLASSES[class_id]


def get_behavior_severity(behavior_name):
    """获取行为严重程度"""
    return BEHAVIOR_SEVERITY.get(behavior_name, 0)


def get_behavior_color(behavior_name):
    """获取行为颜色"""
    return BEHAVIOR_COLORS.get(behavior_name, '#ffffff')


def get_alert_level(behavior_name):
    """获取告警级别"""
    return ALERT_LEVELS.get(behavior_name, 'none')


def update_config(key, value):
    """更新配置"""
    keys = key.split('.')
    config = CONFIG
    for k in keys[:-1]:
        if k not in config:
            config[k] = {}
        config = config[k]
    config[keys[-1]] = value


def save_config(path=None):
    """保存配置到文件"""
    import json
    if path is None:
        path = LOGS_DIR / f'config_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'

    # 转换Path对象为字符串
    def convert_paths(obj):
        if isinstance(obj, Path):
            return str(obj)
        elif isinstance(obj, dict):
            return {k: convert_paths(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_paths(item) for item in obj]
        else:
            return obj

    config_serializable = convert_paths(CONFIG)

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(config_serializable, f, indent=2, ensure_ascii=False)

    print(f"Configuration saved to {path}")
    return path


def load_config(path):
    """从文件加载配置"""
    import json
    with open(path, 'r', encoding='utf-8') as f:
        loaded_config = json.load(f)

    # 递归更新配置
    def update_dict(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and k in d and isinstance(d[k], dict):
                d[k] = update_dict(d[k], v)
            else:
                d[k] = v
        return d

    update_dict(CONFIG, loaded_config)
    print(f"Configuration loaded from {path}")
    return CONFIG


def print_config_summary():
    """打印配置摘要"""
    print("\n" + "=" * 60)
    print("Configuration Summary")
    print("=" * 60)

    print(f"\nSystem:")
    print(f"  Device: {SYSTEM_CONFIG['device']}")
    print(f"  CPU Threads: {SYSTEM_CONFIG['cpu_threads']}")
    print(f"  Memory Limit: {SYSTEM_CONFIG['max_memory_usage'] * 100:.0f}%")

    print(f"\nModel:")
    print(f"  Backbone: {MODEL_CONFIG['backbone']}")
    print(f"  Classes: {MODEL_CONFIG['num_classes']}")
    print(f"  Sequence Length: {MODEL_CONFIG['sequence_length']}")

    print(f"\nTraining:")
    print(f"  Batch Size: {TRAIN_CONFIG['batch_size']}")
    print(f"  Epochs: {TRAIN_CONFIG['epochs']}")
    print(f"  Learning Rate: {TRAIN_CONFIG['learning_rate']}")

    print(f"\nAlert System:")
    print(f"  Enabled: {ALERT_CONFIG['enabled']}")
    print(f"  Confidence Threshold: {ALERT_CONFIG['confidence_threshold']}")
    print(f"  Alert Duration: {ALERT_CONFIG['alert_duration']}s")

    print(f"\nCamera:")
    print(f"  Source: {CAMERA_CONFIG['source']}")
    print(f"  Resolution: {CAMERA_CONFIG['frame_width']}x{CAMERA_CONFIG['frame_height']}")
    print(f"  FPS: {CAMERA_CONFIG['fps']}")

    print(f"\nAPI Server:")
    print(f"  Host: {API_CONFIG['host']}")
    print(f"  Port: {API_CONFIG['port']}")
    print(f"  Debug: {API_CONFIG['debug']}")


def validate_config():
    """验证配置有效性"""
    errors = []

    # 验证模型配置
    if MODEL_CONFIG['num_classes'] != len(BEHAVIOR_CLASSES):
        errors.append(
            f"num_classes ({MODEL_CONFIG['num_classes']}) does not match BEHAVIOR_CLASSES count ({len(BEHAVIOR_CLASSES)})")

    # 验证训练配置
    if TRAIN_CONFIG['batch_size'] <= 0:
        errors.append("batch_size must be positive")

    if TRAIN_CONFIG['learning_rate'] <= 0:
        errors.append("learning_rate must be positive")

    # 验证告警配置
    if ALERT_CONFIG['confidence_threshold'] < 0 or ALERT_CONFIG['confidence_threshold'] > 1:
        errors.append("confidence_threshold must be between 0 and 1")

    if ALERT_CONFIG['alert_duration'] < 0:
        errors.append("alert_duration must be non-negative")

    # 验证摄像头配置
    if CAMERA_CONFIG['fps'] <= 0:
        errors.append("fps must be positive")

    if CAMERA_CONFIG['frame_width'] <= 0 or CAMERA_CONFIG['frame_height'] <= 0:
        errors.append("frame dimensions must be positive")

    # 验证API配置
    if API_CONFIG['port'] < 0 or API_CONFIG['port'] > 65535:
        errors.append("port must be between 0 and 65535")

    if errors:
        print("\nConfiguration errors found:")
        for error in errors:
            print(f"  ✗ {error}")
        return False

    print("\n✓ Configuration is valid")
    return True


# 运行验证
if __name__ == '__main__':
    print_config_summary()
    validate_config()