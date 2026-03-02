#!/usr/bin/env python3
"""
快速启动脚本
"""

import os
import sys
from pathlib import Path


def main():
    """快速启动"""
    print("=" * 60)
    print("驾驶行为检测系统 - 快速启动")
    print("=" * 60)

    print("\n请选择启动模式:")
    print("1. 实时摄像头检测")
    print("2. 视频文件检测")
    print("3. 训练模型")
    print("4. 启动Web服务")
    print("5. 显示系统信息")
    print("6. 下载预训练模型")
    print("0. 退出")

    choice = input("\n请输入选择 (0-6): ").strip()

    if choice == '1':
        os.system('python main.py detect --source 0')
    elif choice == '2':
        video_path = input("请输入视频文件路径: ").strip()
        os.system(f'python main.py detect --source "{video_path}"')
    elif choice == '3':
        os.system('python main.py train')
    elif choice == '4':
        port = input("请输入端口号 (默认5000): ").strip() or "5000"
        os.system(f'python main.py web --port {port}')
    elif choice == '5':
        os.system('python main.py info')
    elif choice == '6':
        print("\n下载预训练模型...")
        os.system('python scripts/download_models.py download --all')
    elif choice == '0':
        print("再见!")
        sys.exit(0)
    else:
        print("无效选择")


if __name__ == '__main__':
    main()