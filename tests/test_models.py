"""
模型测试
"""

import unittest
import torch
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from models.behavior_classifier import DriverBehaviorClassifier
from models.losses import FocalLoss, CombinedLoss
from config import MODEL_CONFIG


class TestModels(unittest.TestCase):
    """测试模型"""

    def setUp(self):
        self.config = MODEL_CONFIG.copy()
        self.batch_size = 2
        self.seq_len = self.config['sequence_length']
        self.input_size = self.config['input_size']

    def test_model_creation(self):
        """测试模型创建"""
        model = DriverBehaviorClassifier(self.config)
        self.assertIsNotNone(model)

    def test_forward_pass(self):
        """测试前向传播"""
        model = DriverBehaviorClassifier(self.config)
        model.eval()

        # 创建随机输入
        x = torch.randn(self.batch_size, self.seq_len, 3,
                        self.input_size[0], self.input_size[1])

        # 前向传播
        with torch.no_grad():
            output, aux_output = model(x)

        self.assertEqual(output.shape, (self.batch_size, self.config['num_classes']))
        self.assertEqual(aux_output.shape, (self.batch_size, self.config['num_classes']))

    def test_different_backbones(self):
        """测试不同骨干网络"""
        backbones = ['resnet50', 'mobilenetv3']

        for backbone in backbones:
            with self.subTest(backbone=backbone):
                config = self.config.copy()
                config['backbone'] = backbone
                model = DriverBehaviorClassifier(config)

                x = torch.randn(1, self.seq_len, 3, self.input_size[0], self.input_size[1])
                with torch.no_grad():
                    output, aux_output = model(x)

                self.assertEqual(output.shape, (1, self.config['num_classes']))

    def test_attention_mechanism(self):
        """测试注意力机制"""
        config = self.config.copy()
        config['use_attention'] = True
        model = DriverBehaviorClassifier(config)

        x = torch.randn(1, self.seq_len, 3, self.input_size[0], self.input_size[1])
        output, aux_output, attention = model(x, return_attention=True)

        self.assertIsNotNone(attention)
        self.assertEqual(attention.shape, (1, self.seq_len))

    def test_loss_functions(self):
        """测试损失函数"""
        # Focal Loss
        focal_loss = FocalLoss(gamma=2)
        predictions = torch.randn(10, 10)
        targets = torch.randint(0, 10, (10,))
        loss = focal_loss(predictions, targets)
        self.assertIsInstance(loss.item(), float)

        # Combined Loss
        combined_loss = CombinedLoss(num_classes=10)
        outputs = torch.randn(10, 10)
        aux_outputs = torch.randn(10, 10)
        loss = combined_loss(outputs, aux_outputs, targets)
        self.assertIsInstance(loss.item(), float)

    def test_model_predict(self):
        """测试预测方法"""
        model = DriverBehaviorClassifier(self.config)
        model.eval()

        # 单帧测试
        single_frame = torch.randn(1, 3, self.input_size[0], self.input_size[1])
        with self.assertRaises(Exception):
            model.predict_behavior(single_frame)

        # 序列测试
        sequence = torch.randn(self.seq_len, 3, self.input_size[0], self.input_size[1])
        pred_class, probs, conf = model.predict_behavior(sequence)

        self.assertIsInstance(pred_class, (int, np.integer))
        self.assertEqual(probs.shape, (self.config['num_classes'],))
        self.assertIsInstance(conf, float)
        self.assertTrue(0 <= conf <= 1)

    def test_model_gpu(self):
        """测试GPU支持"""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        model = DriverBehaviorClassifier(self.config).cuda()
        x = torch.randn(1, self.seq_len, 3, self.input_size[0], self.input_size[1]).cuda()

        with torch.no_grad():
            output, aux_output = model(x)

        self.assertEqual(output.device.type, 'cuda')


if __name__ == '__main__':
    unittest.main()