#!/usr/bin/env python3
"""
驾驶行为检测系统主入口
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent))

from config import CONFIG, LOG_CONFIG
from inference.real_time_detection import RealTimeDetector
from inference.video_detection import VideoDetector
from training.train import Trainer
from webapp.app import create_app
from models import load_model, list_available_models
from utils.helpers import setup_logging, print_banner


def main():
    """主函数"""
    # 设置日志
    logger = setup_logging(LOG_CONFIG)

    # 打印启动信息
    print_banner()

    # 解析命令行参数
    parser = argparse.ArgumentParser(description='驾驶行为检测系统')
    parser.add_argument('mode', choices=['detect', 'train', 'web', 'info'],
                        help='运行模式: detect-实时检测, train-训练模型, web-Web服务, info-系统信息')
    parser.add_argument('--source', '-s', default='0',
                        help='视频源 (摄像头索引或视频文件路径)')
    parser.add_argument('--model', '-m',
                        help='模型文件路径')
    parser.add_argument('--model-type', '-t', choices=['best', 'lightweight', 'accurate'],
                        default='best', help='模型类型')
    parser.add_argument('--output', '-o', help='输出文件路径')
    parser.add_argument('--config', '-c', help='配置文件路径')
    parser.add_argument('--device', '-d', choices=['cpu', 'cuda'],
                        help='运行设备')
    parser.add_argument('--save-video', action='store_true',
                        help='保存检测视频')
    parser.add_argument('--no-display', action='store_true',
                        help='不显示视频窗口')
    parser.add_argument('--port', '-p', type=int, default=5000,
                        help='Web服务端口')

    args = parser.parse_args()

    # 加载配置
    if args.config:
        from config import load_config
        load_config(args.config)
        logger.info(f"Loaded config from {args.config}")

    # 更新设备配置
    if args.device:
        CONFIG['model']['device'] = args.device

    # 根据模式运行
    if args.mode == 'detect':
        run_detection(args)
    elif args.mode == 'train':
        run_training(args)
    elif args.mode == 'web':
        run_web(args)
    elif args.mode == 'info':
        show_info(args)


def run_detection(args):
    """运行检测模式"""
    print("\n" + "=" * 60)
    print("🚗 驾驶行为实时检测系统")
    print("=" * 60)

    # 确定视频源
    if args.source.isdigit():
        source = int(args.source)
        print(f"📷 使用摄像头: Camera {source}")
    else:
        source = args.source
        print(f"🎥 使用视频文件: {source}")

    # 确定模型
    if args.model:
        model_path = args.model
        print(f"📦 使用指定模型: {model_path}")
    else:
        print(f"📦 使用模型类型: {args.model_type}")
        model_path = None

    # 创建检测器
    detector = RealTimeDetector(
        model_path=model_path,
        model_type=args.model_type,
        save_video=args.save_video,
        display=not args.no_display
    )

    # 运行检测
    try:
        detector.run(source=source)
    except KeyboardInterrupt:
        print("\n\n👋 检测已停止")
    except Exception as e:
        print(f"\n❌ 检测出错: {e}")
        raise


def run_training(args):
    """运行训练模式"""
    print("\n" + "=" * 60)
    print("🎯 模型训练")
    print("=" * 60)

    trainer = Trainer()
    trainer.train()


def run_web(args):
    """运行Web服务模式"""
    print("\n" + "=" * 60)
    print("🌐 Web服务启动")
    print("=" * 60)

    app = create_app()

    # 运行Web服务
    print(f"📡 服务地址: http://{CONFIG['api']['host']}:{args.port}")
    print("📝 按 Ctrl+C 停止服务")
    print()

    app.run(
        host=CONFIG['api']['host'],
        port=args.port,
        debug=CONFIG['api']['debug'],
        ssl_context=CONFIG['api']['ssl_context']
    )


def show_info(args):
    """显示系统信息"""
    print("\n" + "=" * 60)
    print("ℹ️ 系统信息")
    print("=" * 60)

    # 系统信息
    import platform
    import torch
    import psutil
    import cv2

    print(f"\n📦 系统:")
    print(f"  OS: {platform.system()} {platform.release()}")
    print(f"  Python: {platform.python_version()}")
    print(f"  CPU: {platform.processor()}")
    print(f"  RAM: {psutil.virtual_memory().total / (1024 ** 3):.1f} GB")

    print(f"\n🔧 依赖版本:")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda if torch.cuda.is_available() else 'Not available'}")
    print(f"  OpenCV: {cv2.__version__}")

    print(f"\n🎮 GPU信息:")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"     Memory: {torch.cuda.get_device_properties(i).total_memory / 1024 ** 3:.1f} GB")
    else:
        print("  未检测到GPU")

    # 模型信息
    print(f"\n📁 模型目录: {CONFIG['model']['models_dir']}")
    list_available_models()

    # 配置信息
    print(f"\n⚙️ 当前配置:")
    print(f"  设备: {CONFIG['model']['device']}")
    print(f"  骨干网络: {CONFIG['model']['backbone']}")
    print(f"  序列长度: {CONFIG['model']['sequence_length']}")
    print(f"  行为类别数: {CONFIG['model']['num_classes']}")


if __name__ == '__main__':
    main()