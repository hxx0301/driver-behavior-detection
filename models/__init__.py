"""
模型模块初始化文件
"""

from .behavior_classifier import DriverBehaviorClassifier
from .cnn_model import CNNFeatureExtractor
from .attention import SpatialAttention, TemporalAttention
from .losses import FocalLoss, LabelSmoothingLoss, CombinedLoss

__all__ = [
    'DriverBehaviorClassifier',
    'CNNFeatureExtractor',
    'SpatialAttention',
    'TemporalAttention',
    'FocalLoss',
    'LabelSmoothingLoss',
    'CombinedLoss',
    'load_model',
    'get_model_info',
    'list_available_models'
]

import torch
import json
from pathlib import Path
from typing import Optional, Dict, Any

# 模型信息文件
MODELS_DIR = Path(__file__).parent
MODELS_INFO_FILE = MODELS_DIR / 'models_info.json'

def load_model(model_path: Optional[str] = None,
               model_type: str = 'best',
               device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
               config: Optional[Dict[str, Any]] = None):
    """
    加载模型
    """
    from config import MODEL_CONFIG

    if model_path is None:
        model_path = _get_model_path(model_type)
        if model_path is None:
            raise FileNotFoundError(
                f"No model of type '{model_type}' found. "
                "Please run scripts/download_models.py to download models."
            )

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"Loading model from: {model_path}")

    # 使用默认配置或传入的配置
    if config is None:
        config = MODEL_CONFIG.copy()

    # 创建模型
    model = DriverBehaviorClassifier(config)

    # 加载权重
    try:
        checkpoint = torch.load(model_path, map_location=device)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            epoch = checkpoint.get('epoch', 'unknown')
            accuracy = checkpoint.get('accuracy', 'unknown')
            print(f"  Model info: epoch={epoch}, accuracy={accuracy}%")
        else:
            # 直接加载状态字典
            model.load_state_dict(checkpoint)

        model.to(device)
        model.eval()

        print(f"✓ Model loaded successfully on {device}")
        return model

    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")

def _get_model_path(model_type: str) -> Optional[Path]:
    """获取模型路径"""
    # 优先从models_info.json获取
    if MODELS_INFO_FILE.exists():
        with open(MODELS_INFO_FILE, 'r') as f:
            models_info = json.load(f)

        for filename, info in models_info.items():
            if info.get('type') == model_type:
                path = Path(info['path'])
                if path.exists():
                    return path

    # 否则在models目录下查找
    if model_type == 'best':
        candidates = ['best_model.pth', 'driver_behavior_resnet50.pth']
    elif model_type == 'lightweight':
        candidates = ['driver_behavior_mobilenet.pth', 'mobilenet_model.pth']
    elif model_type == 'accurate':
        candidates = ['driver_behavior_resnet50.pth', 'resnet50_model.pth']
    else:
        candidates = ['best_model.pth']

    for candidate in candidates:
        model_path = MODELS_DIR / candidate
        if model_path.exists():
            return model_path

    return None

def get_model_info() -> Dict[str, Any]:
    """获取模型信息"""
    info = {
        'models_dir': str(MODELS_DIR),
        'available_models': []
    }

    for model_file in MODELS_DIR.glob("*.pth"):
        try:
            size_mb = model_file.stat().st_size / (1024 * 1024)
            model_info = {
                'name': model_file.name,
                'size_mb': round(size_mb, 2),
                'path': str(model_file)
            }

            # 尝试读取模型信息
            try:
                checkpoint = torch.load(model_file, map_location='cpu')
                if 'epoch' in checkpoint:
                    model_info['epoch'] = checkpoint['epoch']
                if 'accuracy' in checkpoint:
                    model_info['accuracy'] = checkpoint['accuracy']
                if 'config' in checkpoint:
                    model_info['config'] = checkpoint['config']
            except:
                pass

            info['available_models'].append(model_info)
        except:
            pass

    return info

def list_available_models():
    """列出可用模型"""
    info = get_model_info()

    print("\n" + "="*60)
    print("Available Models in models/ directory:")
    print("="*60)

    if not info['available_models']:
        print("No model files found in models/ directory")
        print("\nTo download models, run:")
        print("  python scripts/download_models.py download --all")
        return

    for model in info['available_models']:
        status = "✓" if model.get('accuracy') else "?"
        print(f"[{status}] {model['name']}")
        print(f"      Size: {model['size_mb']} MB")
        if 'epoch' in model:
            print(f"      Epoch: {model['epoch']}")
        if 'accuracy' in model:
            print(f"      Accuracy: {model['accuracy']:.2f}%")
        print()