#!/usr/bin/env python3
"""
模型下载脚本
从 releases 或预训练模型源下载模型文件
"""

import os
import sys
import requests
import hashlib
import json
from pathlib import Path
from tqdm import tqdm
import argparse
import zipfile
import tarfile

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from config import MODELS_DIR, BASE_DIR


class ModelDownloader:
    """模型下载器"""

    def __init__(self):
        self.models_dir = MODELS_DIR
        self.models_dir.mkdir(exist_ok=True)

        # 模型配置
        self.models_config = {
            'driver_behavior_resnet50': {
                'url': 'https://github.com/yourusername/driver-behavior-detection/releases/download/v1.0/driver_behavior_resnet50.pth',
                'filename': 'driver_behavior_resnet50.pth',
                'md5': 'your_md5_hash_here',  # 实际使用时替换为真实的MD5
                'size_mb': 98,
                'description': 'ResNet50 backbone model'
            },
            'driver_behavior_mobilenet': {
                'url': 'https://github.com/yourusername/driver-behavior-detection/releases/download/v1.0/driver_behavior_mobilenet.pth',
                'filename': 'driver_behavior_mobilenet.pth',
                'md5': 'your_md5_hash_here',
                'size_mb': 21,
                'description': 'MobileNetV3 backbone model (lightweight)'
            },
            'driver_behavior_ensemble': {
                'url': 'https://github.com/yourusername/driver-behavior-detection/releases/download/v1.0/driver_behavior_ensemble.pth',
                'filename': 'driver_behavior_ensemble.pth',
                'md5': 'your_md5_hash_here',
                'size_mb': 156,
                'description': 'Ensemble model (best accuracy)'
            },
            'pretrained_resnet50': {
                'url': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
                'filename': 'resnet50_pretrained.pth',
                'md5': '19c8e357',
                'size_mb': 98,
                'description': 'PyTorch pretrained ResNet50'
            }
        }

    def list_available_models(self):
        """列出可用的模型"""
        print("\n" + "=" * 60)
        print("Available Models:")
        print("=" * 60)

        for model_id, config in self.models_config.items():
            status = "✓" if self.check_model_exists(config['filename']) else "✗"
            size = config.get('size_mb', '?')
            print(f"[{status}] {model_id}")
            print(f"      File: {config['filename']}")
            print(f"      Size: {size} MB")
            print(f"      Desc: {config['description']}")
            print()

    def check_model_exists(self, filename):
        """检查模型文件是否存在"""
        model_path = self.models_dir / filename
        return model_path.exists()

    def verify_file(self, filepath, expected_md5):
        """验证文件MD5"""
        if not expected_md5 or expected_md5 == 'your_md5_hash_here':
            return True  # 跳过验证如果MD5未设置

        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest() == expected_md5

    def download_file(self, url, filename, expected_md5=None):
        """下载文件"""
        filepath = self.models_dir / filename

        # 检查是否已存在
        if filepath.exists():
            if expected_md5 and self.verify_file(filepath, expected_md5):
                print(f"✓ {filename} already exists and is valid")
                return True
            else:
                print(f"! {filename} exists but is corrupted, re-downloading...")

        # 下载文件
        print(f"Downloading {filename}...")
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()

            # 获取文件大小
            total_size = int(response.headers.get('content-length', 0))

            # 使用tqdm显示进度
            with open(filepath, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=filename) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            # 验证文件
            if expected_md5 and not self.verify_file(filepath, expected_md5):
                print(f"✗ {filename} download failed: MD5 mismatch")
                filepath.unlink()  # 删除损坏的文件
                return False

            print(f"✓ {filename} downloaded successfully")
            return True

        except Exception as e:
            print(f"✗ Error downloading {filename}: {e}")
            if filepath.exists():
                filepath.unlink()
            return False

    def download_model(self, model_id):
        """下载指定模型"""
        if model_id not in self.models_config:
            print(f"✗ Model {model_id} not found")
            self.list_available_models()
            return False

        config = self.models_config[model_id]
        return self.download_file(
            config['url'],
            config['filename'],
            config.get('md5')
        )

    def download_all(self):
        """下载所有模型"""
        success = True
        for model_id in self.models_config:
            if not self.download_model(model_id):
                success = False
        return success

    def extract_archive(self, archive_path, extract_to=None):
        """解压归档文件"""
        if extract_to is None:
            extract_to = self.models_dir

        archive_path = Path(archive_path)

        if archive_path.suffix == '.zip':
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
            print(f"✓ Extracted {archive_path.name} to {extract_to}")

        elif archive_path.suffix in ['.tar', '.gz', '.bz2']:
            with tarfile.open(archive_path, 'r:*') as tar_ref:
                tar_ref.extractall(extract_to)
            print(f"✓ Extracted {archive_path.name} to {extract_to}")
        else:
            print(f"✗ Unsupported archive format: {archive_path.suffix}")


class ModelManager:
    """模型管理器"""

    def __init__(self):
        self.models_dir = MODELS_DIR
        self.models_info_file = self.models_dir / 'models_info.json'
        self.models_info = self.load_models_info()

    def load_models_info(self):
        """加载模型信息"""
        if self.models_info_file.exists():
            with open(self.models_info_file, 'r') as f:
                return json.load(f)
        return {}

    def save_models_info(self):
        """保存模型信息"""
        with open(self.models_info_file, 'w') as f:
            json.dump(self.models_info, f, indent=2)

    def register_model(self, model_path, model_type, description=""):
        """注册模型"""
        model_path = Path(model_path)
        if not model_path.exists():
            print(f"✗ Model file not found: {model_path}")
            return False

        # 获取文件信息
        stat = model_path.stat()
        model_info = {
            'path': str(model_path),
            'filename': model_path.name,
            'size_mb': stat.st_size / (1024 * 1024),
            'modified': stat.st_mtime,
            'type': model_type,
            'description': description,
            'registered': str(Path(__file__).parent.parent)
        }

        self.models_info[model_path.name] = model_info
        self.save_models_info()
        print(f"✓ Model registered: {model_path.name}")
        return True

    def list_registered_models(self):
        """列出已注册的模型"""
        if not self.models_info:
            print("No registered models found")
            return

        print("\n" + "=" * 60)
        print("Registered Models:")
        print("=" * 60)

        for filename, info in self.models_info.items():
            print(f"📦 {filename}")
            print(f"   Type: {info.get('type', 'unknown')}")
            print(f"   Size: {info['size_mb']:.2f} MB")
            print(f"   Path: {info['path']}")
            if info.get('description'):
                print(f"   Desc: {info['description']}")
            print()

    def get_model_path(self, model_name=None, model_type='best'):
        """获取模型路径"""
        if model_name:
            # 通过文件名查找
            for filename, info in self.models_info.items():
                if model_name in filename:
                    return info['path']
        else:
            # 获取指定类型的模型
            for filename, info in self.models_info.items():
                if info.get('type') == model_type:
                    return info['path']

        # 返回第一个可用模型
        if self.models_info:
            first_model = next(iter(self.models_info.values()))
            return first_model['path']

        return None

    def delete_model(self, filename):
        """删除模型"""
        if filename in self.models_info:
            model_path = Path(self.models_info[filename]['path'])
            if model_path.exists():
                model_path.unlink()
            del self.models_info[filename]
            self.save_models_info()
            print(f"✓ Model deleted: {filename}")
            return True
        return False


def main():
    parser = argparse.ArgumentParser(description='Download and manage models')
    parser.add_argument('action', choices=['list', 'download', 'register', 'manage'],
                        help='Action to perform')
    parser.add_argument('--model', '-m', help='Model ID or filename')
    parser.add_argument('--all', '-a', action='store_true', help='Download all models')
    parser.add_argument('--type', '-t', help='Model type for registration')
    parser.add_argument('--desc', '-d', help='Model description')

    args = parser.parse_args()

    downloader = ModelDownloader()
    manager = ModelManager()

    if args.action == 'list':
        downloader.list_available_models()
        manager.list_registered_models()

    elif args.action == 'download':
        if args.all:
            downloader.download_all()
        elif args.model:
            downloader.download_model(args.model)
        else:
            print("Please specify --model or --all")

    elif args.action == 'register':
        if args.model and args.type:
            manager.register_model(args.model, args.type, args.desc or "")
        else:
            print("Please specify --model and --type")

    elif args.action == 'manage':
        while True:
            print("\nModel Management Menu:")
            print("1. List registered models")
            print("2. Register a model")
            print("3. Delete a model")
            print("4. Get model path")
            print("5. Exit")

            choice = input("\nEnter choice (1-5): ").strip()

            if choice == '1':
                manager.list_registered_models()

            elif choice == '2':
                model_path = input("Enter model path: ").strip()
                model_type = input("Enter model type (best/latest/experimental): ").strip()
                description = input("Enter description (optional): ").strip()
                manager.register_model(model_path, model_type, description)

            elif choice == '3':
                manager.list_registered_models()
                filename = input("Enter filename to delete: ").strip()
                confirm = input(f"Are you sure you want to delete {filename}? (y/N): ").strip()
                if confirm.lower() == 'y':
                    manager.delete_model(filename)

            elif choice == '4':
                model_name = input("Enter model name (or press Enter for default): ").strip()
                model_path = manager.get_model_path(model_name if model_name else None)
                if model_path:
                    print(f"Model path: {model_path}")
                else:
                    print("No model found")

            elif choice == '5':
                break


if __name__ == '__main__':
    main()