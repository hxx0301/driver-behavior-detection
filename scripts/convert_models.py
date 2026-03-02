#!/usr/bin/env python3
"""
模型转换脚本
在不同格式之间转换模型
"""

import torch
import argparse
from pathlib import Path
import sys

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from models.behavior_classifier import DriverBehaviorClassifier
from config import MODEL_CONFIG


class ModelConverter:
    """模型转换器"""

    def __init__(self):
        self.supported_formats = ['pth', 'pt', 'onnx', 'torchscript']

    def to_onnx(self, input_path, output_path=None):
        """转换为ONNX格式"""
        if output_path is None:
            output_path = Path(input_path).with_suffix('.onnx')

        print(f"Converting {input_path} to ONNX...")

        # 加载模型
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = DriverBehaviorClassifier(MODEL_CONFIG)
        checkpoint = torch.load(input_path, map_location=device)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.eval()
        model.to(device)

        # 创建示例输入
        dummy_input = torch.randn(1, MODEL_CONFIG['sequence_length'], 3,
                                  MODEL_CONFIG['input_size'][0],
                                  MODEL_CONFIG['input_size'][1]).to(device)

        # 导出ONNX
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output', 'aux_output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )

        print(f"✓ Converted to ONNX: {output_path}")
        return output_path

    def to_torchscript(self, input_path, output_path=None):
        """转换为TorchScript格式"""
        if output_path is None:
            output_path = Path(input_path).with_suffix('.pt')

        print(f"Converting {input_path} to TorchScript...")

        # 加载模型
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = DriverBehaviorClassifier(MODEL_CONFIG)
        checkpoint = torch.load(input_path, map_location=device)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.eval()
        model.to(device)

        # 转换为TorchScript
        example = torch.randn(1, MODEL_CONFIG['sequence_length'], 3,
                              MODEL_CONFIG['input_size'][0],
                              MODEL_CONFIG['input_size'][1]).to(device)

        traced_script_module = torch.jit.trace(model, example)
        traced_script_module.save(output_path)

        print(f"✓ Converted to TorchScript: {output_path}")
        return output_path

    def to_coreml(self, input_path, output_path=None):
        """转换为CoreML格式 (需要coremltools)"""
        try:
            import coremltools as ct
        except ImportError:
            print("coremltools not installed. Install with: pip install coremltools")
            return None

        if output_path is None:
            output_path = Path(input_path).with_suffix('.mlmodel')

        print(f"Converting {input_path} to CoreML...")

        # 先转换为ONNX
        onnx_path = self.to_onnx(input_path, Path(input_path).with_suffix('.onnx'))

        # 然后转换为CoreML
        model = ct.converters.onnx.convert(model=onnx_path)
        model.save(output_path)

        print(f"✓ Converted to CoreML: {output_path}")
        return output_path

    def to_tflite(self, input_path, output_path=None):
        """转换为TFLite格式 (需要tensorflow)"""
        try:
            import tensorflow as tf
        except ImportError:
            print("TensorFlow not installed. Install with: pip install tensorflow")
            return None

        if output_path is None:
            output_path = Path(input_path).with_suffix('.tflite')

        print(f"Converting {input_path} to TFLite...")

        # 先转换为ONNX
        onnx_path = self.to_onnx(input_path, Path(input_path).with_suffix('.onnx'))

        # 然后使用onnx2tf转换
        try:
            import onnx
            from onnx_tf.backend import prepare

            onnx_model = onnx.load(onnx_path)
            tf_rep = prepare(onnx_model)

            # 转换为TFLite
            converter = tf.lite.TFLiteConverter.from_saved_model(tf_rep)
            tflite_model = converter.convert()

            with open(output_path, 'wb') as f:
                f.write(tflite_model)

            print(f"✓ Converted to TFLite: {output_path}")
            return output_path

        except Exception as e:
            print(f"Error converting to TFLite: {e}")
            return None

    def quantize(self, input_path, output_path=None, quantization='int8'):
        """量化模型"""
        if output_path is None:
            output_path = Path(input_path).with_suffix(f'.quantized{Path(input_path).suffix}')

        print(f"Quantizing {input_path} to {quantization}...")

        # 加载模型
        device = torch.device('cpu')
        model = DriverBehaviorClassifier(MODEL_CONFIG)
        checkpoint = torch.load(input_path, map_location=device)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.eval()
        model.to(device)

        # 量化
        if quantization == 'int8':
            quantized_model = torch.quantization.quantize_dynamic(
                model, {torch.nn.Linear, torch.nn.LSTM}, dtype=torch.qint8
            )
        elif quantization == 'fp16':
            model.half()
            quantized_model = model
        else:
            print(f"Unsupported quantization: {quantization}")
            return None

        # 保存
        torch.save(quantized_model.state_dict(), output_path)

        # 计算压缩率
        original_size = Path(input_path).stat().st_size
        quantized_size = output_path.stat().st_size
        ratio = (1 - quantized_size / original_size) * 100

        print(f"✓ Quantized model saved: {output_path}")
        print(f"  Original size: {original_size / (1024 * 1024):.2f} MB")
        print(f"  Quantized size: {quantized_size / (1024 * 1024):.2f} MB")
        print(f"  Compression ratio: {ratio:.1f}%")

        return output_path


def main():
    parser = argparse.ArgumentParser(description='Convert model formats')
    parser.add_argument('input', help='Input model file')
    parser.add_argument('--format', '-f', choices=['onnx', 'torchscript', 'coreml', 'tflite'],
                        default='onnx', help='Output format')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--quantize', '-q', choices=['int8', 'fp16'],
                        help='Quantize model')

    args = parser.parse_args()

    converter = ModelConverter()
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return

    # 转换格式
    if args.format == 'onnx':
        output = converter.to_onnx(args.input, args.output)
    elif args.format == 'torchscript':
        output = converter.to_torchscript(args.input, args.output)
    elif args.format == 'coreml':
        output = converter.to_coreml(args.input, args.output)
    elif args.format == 'tflite':
        output = converter.to_tflite(args.input, args.output)

    # 量化
    if args.quantize and output:
        converter.quantize(output, quantization=args.quantize)


if __name__ == '__main__':
    main()