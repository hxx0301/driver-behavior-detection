"""
辅助工具函数
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import torch


def setup_logging(log_config: Dict) -> logging.Logger:
    """设置日志"""
    log_level = getattr(logging, log_config.get('log_level', 'INFO'))
    log_file = log_config.get('log_file', 'logs/app.log')
    log_format = log_config.get('log_format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # 创建日志目录
    Path(log_file).parent.mkdir(exist_ok=True)

    # 配置日志
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger(__name__)


def print_banner():
    """打印启动横幅"""
    banner = """
    ╔══════════════════════════════════════════════════════════╗
    ║     🚗 驾驶行为不端检测系统 v1.0.0                       ║
    ║     Deep Learning based Driver Behavior Detection        ║
    ╚══════════════════════════════════════════════════════════╝
    """
    print(banner)


class Timer:
    """计时器类"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.start_time = time.time()

    def elapsed(self):
        return time.time() - self.start_time

    def __enter__(self):
        self.reset()
        return self

    def __exit__(self, *args):
        print(f"Elapsed time: {self.elapsed():.3f}s")


class AverageMeter:
    """计算和存储平均值和当前值"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_json(data: Any, path: str):
    """保存JSON文件"""
    path = Path(path)
    path.parent.mkdir(exist_ok=True)

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, torch.Tensor):
                return obj.cpu().numpy().tolist()
            return super().default(obj)

    with open(path, 'w') as f:
        json.dump(data, f, cls=NumpyEncoder, indent=2)


def load_json(path: str) -> Any:
    """加载JSON文件"""
    with open(path, 'r') as f:
        return json.load(f)


def ensure_dir(path: str):
    """确保目录存在"""
    Path(path).mkdir(parents=True, exist_ok=True)


def get_timestamp() -> str:
    """获取时间戳字符串"""
    return time.strftime("%Y%m%d_%H%M%S")


def set_seed(seed: int):
    """设置随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    """统计模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """获取可用设备"""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def to_device(data: Any, device: torch.device) -> Any:
    """将数据移动到指定设备"""
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [to_device(v, device) for v in data]
    else:
        return data


def get_memory_usage() -> Dict:
    """获取内存使用情况"""
    import psutil
    import GPUtil

    memory = {}

    # CPU内存
    cpu_memory = psutil.virtual_memory()
    memory['cpu'] = {
        'total': cpu_memory.total / (1024 ** 3),
        'available': cpu_memory.available / (1024 ** 3),
        'percent': cpu_memory.percent
    }

    # GPU内存
    if torch.cuda.is_available():
        gpus = GPUtil.getGPUs()
        memory['gpu'] = []
        for gpu in gpus:
            memory['gpu'].append({
                'name': gpu.name,
                'total': gpu.memoryTotal,
                'used': gpu.memoryUsed,
                'free': gpu.memoryFree,
                'percent': gpu.memoryUtil * 100
            })

    return memory