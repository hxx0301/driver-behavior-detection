#!/usr/bin/env python3
"""
性能基准测试脚本
"""

import torch
import time
import numpy as np
import psutil
import GPUtil
from pathlib import Path
import sys
import argparse

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from models.behavior_classifier import DriverBehaviorClassifier
from config import MODEL_CONFIG


class Benchmark:
    """性能基准测试"""

    def __init__(self, model_config):
        self.config = model_config
        self.device = torch.device(model_config['device'])

    def measure_inference_time(self, model, input_tensor, num_runs=100, warmup=10):
        """测量推理时间"""
        # 预热
        for _ in range(warmup):
            _ = model(input_tensor)

        # 同步
        if self.device.type == 'cuda':
            torch.cuda.synchronize()

        # 计时
        times = []
        for _ in range(num_runs):
            start = time.time()
            _ = model(input_tensor)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            end = time.time()
            times.append((end - start) * 1000)  # 转换为毫秒

        return {
            'mean': np.mean(times),
            'std': np.std(times),
            'min': np.min(times),
            'max': np.max(times),
            'p95': np.percentile(times, 95),
            'p99': np.percentile(times, 99)
        }

    def measure_memory_usage(self, model, input_tensor):
        """测量内存使用"""
        memory_info = {}

        # CPU内存
        process = psutil.Process()
        cpu_memory_before = process.memory_info().rss / 1024 / 1024  # MB

        # 前向传播
        _ = model(input_tensor)

        cpu_memory_after = process.memory_info().rss / 1024 / 1024
        memory_info['cpu_memory_mb'] = cpu_memory_after - cpu_memory_before

        # GPU内存
        if self.device.type == 'cuda' and torch.cuda.is_available():
            memory_info['gpu_memory_mb'] = torch.cuda.memory_allocated() / 1024 / 1024
            memory_info['gpu_cached_mb'] = torch.cuda.memory_reserved() / 1024 / 1024

        return memory_info

    def measure_flops(self, model, input_tensor):
        """测量FLOPs"""
        try:
            from thop import profile
            flops, params = profile(model, inputs=(input_tensor,))
            return {
                'flops': flops / 1e9,  # GFLOPs
                'params': params / 1e6  # Million
            }
        except ImportError:
            print("thop not installed. Install with: pip install thop")
            return {}

    def run_benchmark(self, backbones=['resnet50', 'mobilenetv3']):
        """运行基准测试"""
        results = {}

        for backbone in backbones:
            print(f"\n{'=' * 60}")
            print(f"Benchmarking {backbone}")
            print(f"{'=' * 60}")

            # 创建模型
            config = self.config.copy()
            config['backbone'] = backbone
            model = DriverBehaviorClassifier(config).to(self.device)
            model.eval()

            # 创建输入
            batch_size = 1
            seq_len = config['sequence_length']
            input_size = config['input_size']
            input_tensor = torch.randn(
                batch_size, seq_len, 3, input_size[0], input_size[1]
            ).to(self.device)

            # 测量推理时间
            print("\n📊 Inference Time (ms):")
            time_stats = self.measure_inference_time(model, input_tensor)
            for key, value in time_stats.items():
                print(f"  {key}: {value:.2f}")

            # 测量内存使用
            print("\n📊 Memory Usage:")
            memory_stats = self.measure_memory_usage(model, input_tensor)
            for key, value in memory_stats.items():
                print(f"  {key}: {value:.2f} MB")

            # 测量FLOPs
            print("\n📊 Model Complexity:")
            flops_stats = self.measure_flops(model, input_tensor)
            if flops_stats:
                print(f"  FLOPs: {flops_stats['flops']:.2f} G")
                print(f"  Parameters: {flops_stats['params']:.2f} M")

            results[backbone] = {
                'inference_time': time_stats,
                'memory': memory_stats,
                'complexity': flops_stats
            }

        return results

    def print_summary(self, results):
        """打印总结"""
        print("\n" + "=" * 60)
        print("Benchmark Summary")
        print("=" * 60)

        for backbone, metrics in results.items():
            print(f"\n{backbone}:")
            print(f"  Inference Time: {metrics['inference_time']['mean']:.2f} ms")
            print(f"  CPU Memory: {metrics['memory'].get('cpu_memory_mb', 0):.2f} MB")
            if 'gpu_memory_mb' in metrics['memory']:
                print(f"  GPU Memory: {metrics['memory']['gpu_memory_mb']:.2f} MB")
            if 'complexity' in metrics and metrics['complexity']:
                print(f"  FLOPs: {metrics['complexity']['flops']:.2f} G")
                print(f"  Parameters: {metrics['complexity']['params']:.2f} M")


def main():
    parser = argparse.ArgumentParser(description='Run benchmark')
    parser.add_argument('--backbones', nargs='+',
                        default=['resnet50', 'mobilenetv3'],
                        help='Backbones to benchmark')
    parser.add_argument('--device', choices=['cpu', 'cuda'],
                        help='Device to run on')

    args = parser.parse_args()

    # 更新配置
    config = MODEL_CONFIG.copy()
    if args.device:
        config['device'] = args.device

    # 运行基准测试
    benchmark = Benchmark(config)
    results = benchmark.run_benchmark(args.backbones)
    benchmark.print_summary(results)


if __name__ == '__main__':
    main()