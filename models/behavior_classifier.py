"""
驾驶行为分类模型
包含空间特征提取、时序建模和注意力机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Optional, Tuple, List, Dict
import math


class SpatialAttention(nn.Module):
    """空间注意力模块"""

    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(in_channels // 8)
        self.conv2 = nn.Conv2d(in_channels // 8, 1, kernel_size=1)

    def forward(self, x):
        # x: [B, C, H, W]
        batch_size, channels, height, width = x.size()

        # 生成注意力图
        attention = F.relu(self.bn1(self.conv1(x)))
        attention = torch.sigmoid(self.conv2(attention))

        # 应用注意力
        x = x * attention

        return x


class TemporalAttention(nn.Module):
    """时序注意力模块"""

    def __init__(self, hidden_size):
        super().__init__()
        self.attention_weights = nn.Linear(hidden_size, 1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, lstm_outputs):
        # lstm_outputs: [B, T, H]
        attention_scores = self.attention_weights(lstm_outputs)  # [B, T, 1]
        attention_weights = self.softmax(attention_scores.squeeze(-1))  # [B, T]

        # 加权求和
        attended = torch.sum(lstm_outputs * attention_weights.unsqueeze(-1), dim=1)

        return attended, attention_weights


class CNNFeatureExtractor(nn.Module):
    """CNN特征提取器"""

    def __init__(self, backbone_name='resnet50', pretrained=True):
        super().__init__()

        self.backbone_name = backbone_name

        if backbone_name == 'resnet50':
            backbone = models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
            self.feature_dim = backbone.fc.in_features
            # 移除最后的全连接层和池化层
            self.backbone = nn.Sequential(*list(backbone.children())[:-2])

        elif backbone_name == 'resnet101':
            backbone = models.resnet101(weights='IMAGENET1K_V1' if pretrained else None)
            self.feature_dim = 2048
            self.backbone = nn.Sequential(*list(backbone.children())[:-2])

        elif backbone_name == 'mobilenetv3':
            backbone = models.mobilenet_v3_large(weights='IMAGENET1K_V1' if pretrained else None)
            self.feature_dim = 960
            self.backbone = backbone.features

        elif backbone_name == 'efficientnet':
            backbone = models.efficientnet_b0(weights='IMAGENET1K_V1' if pretrained else None)
            self.feature_dim = 1280
            self.backbone = backbone.features

        elif backbone_name == 'densenet':
            backbone = models.densenet121(weights='IMAGENET1K_V1' if pretrained else None)
            self.feature_dim = 1024
            self.backbone = backbone.features

        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # 空间注意力
        self.spatial_attention = SpatialAttention(self.feature_dim)

        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 特征投影
        self.projection = nn.Linear(self.feature_dim, self.feature_dim)

    def forward(self, x):
        # x: [B, C, H, W]
        features = self.backbone(x)

        # 应用空间注意力
        features = self.spatial_attention(features)

        # 全局平均池化
        features = self.global_avg_pool(features)
        features = features.view(features.size(0), -1)

        # 特征投影
        features = self.projection(features)

        return features


class DriverBehaviorClassifier(nn.Module):
    """驾驶行为分类器"""

    def __init__(self, config: Dict):
        """
        初始化分类器
        Args:
            config: 模型配置字典
        """
        super().__init__()

        self.config = config
        self.num_classes = config['num_classes']
        self.sequence_length = config['sequence_length']

        # CNN特征提取器
        self.cnn_extractor = CNNFeatureExtractor(
            backbone_name=config['backbone'],
            pretrained=config['pretrained']
        )

        # 特征维度
        cnn_features_dim = self.cnn_extractor.feature_dim

        # 时序建模
        lstm_hidden_size = config['hidden_size']
        lstm_num_layers = config['num_lstm_layers']
        lstm_dropout = config['lstm_dropout']
        bidirectional = config.get('bidirectional', True)

        self.lstm = nn.LSTM(
            input_size=cnn_features_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # LSTM输出维度
        lstm_output_dim = lstm_hidden_size * (2 if bidirectional else 1)

        # 时序注意力
        self.use_attention = config.get('use_attention', True)
        if self.use_attention:
            self.temporal_attention = TemporalAttention(lstm_output_dim)

        # 特征融合方式
        self.feature_fusion = config.get('feature_fusion', 'concat')

        if self.feature_fusion == 'concat':
            fusion_dim = lstm_output_dim + cnn_features_dim
        elif self.feature_fusion == 'add':
            fusion_dim = lstm_output_dim
            # 需要将CNN特征投影到相同维度
            self.cnn_projection = nn.Linear(cnn_features_dim, lstm_output_dim)
        else:  # attention
            fusion_dim = lstm_output_dim
            self.fusion_attention = nn.MultiheadAttention(lstm_output_dim, num_heads=8)

        # 特征融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, self.num_classes)
        )

        # 辅助分类器（用于中间监督）
        self.aux_classifier = nn.Linear(lstm_output_dim, self.num_classes)

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x, return_attention=False):
        """
        前向传播
        Args:
            x: 输入张量 [B, T, C, H, W]
            return_attention: 是否返回注意力权重
        Returns:
            output: 分类结果 [B, num_classes]
            aux_output: 辅助分类结果 [B, num_classes]
            attention_weights: 注意力权重（可选）
        """
        batch_size, seq_len, c, h, w = x.shape

        # 重塑输入以便CNN处理
        x_cnn = x.view(batch_size * seq_len, c, h, w)

        # CNN特征提取
        cnn_features = self.cnn_extractor(x_cnn)  # [B*T, D_cnn]
        cnn_features = cnn_features.view(batch_size, seq_len, -1)

        # 取最后一个时间步的CNN特征用于融合
        last_cnn_features = cnn_features[:, -1, :]

        # LSTM时序建模
        lstm_outputs, (hidden, cell) = self.lstm(cnn_features)

        # 时序特征
        if self.use_attention:
            attended_features, attention_weights = self.temporal_attention(lstm_outputs)
            temporal_features = attended_features
        else:
            temporal_features = lstm_outputs[:, -1, :]
            attention_weights = None

        # 辅助分类
        aux_output = self.aux_classifier(temporal_features)

        # 特征融合
        if self.feature_fusion == 'concat':
            fused_features = torch.cat([temporal_features, last_cnn_features], dim=1)
        elif self.feature_fusion == 'add':
            projected_cnn = self.cnn_projection(last_cnn_features)
            fused_features = temporal_features + projected_cnn
        else:  # attention
            # 使用多头注意力融合
            temporal_features = temporal_features.unsqueeze(0)  # [1, B, D]
            cnn_features_proj = self.cnn_projection(last_cnn_features).unsqueeze(0)
            fused_features, _ = self.fusion_attention(
                temporal_features, cnn_features_proj, cnn_features_proj
            )
            fused_features = fused_features.squeeze(0)

        fused_features = self.fusion_layer(fused_features)

        # 最终分类
        output = self.classifier(fused_features)

        if return_attention:
            return output, aux_output, attention_weights

        return output, aux_output

    def predict_behavior(self, frame_sequence):
        """
        预测行为
        Args:
            frame_sequence: 帧序列 [T, C, H, W] 或 [B, T, C, H, W]
        Returns:
            predicted_class: 预测类别
            probabilities: 各类别概率
            confidence: 置信度
        """
        self.eval()
        with torch.no_grad():
            # 处理输入维度
            if len(frame_sequence.shape) == 4:
                frame_sequence = frame_sequence.unsqueeze(0)

            # 移至设备
            device = next(self.parameters()).device
            frame_sequence = frame_sequence.to(device)

            # 前向传播
            outputs, aux_outputs = self.forward(frame_sequence)

            # 计算概率
            probabilities = F.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1)
            confidence = probabilities[0][predicted_class[0]].item()

        return predicted_class.cpu().numpy()[0], probabilities.cpu().numpy()[0], confidence

    def get_intermediate_features(self, x):
        """获取中间层特征（用于可视化）"""
        features = {}

        batch_size, seq_len, c, h, w = x.shape
        x_cnn = x.view(batch_size * seq_len, c, h, w)

        # CNN特征
        cnn_features = self.cnn_extractor(x_cnn)
        features['cnn'] = cnn_features.view(batch_size, seq_len, -1)

        # LSTM输出
        lstm_outputs, _ = self.lstm(features['cnn'])
        features['lstm'] = lstm_outputs

        # 注意力加权特征
        if self.use_attention:
            attended, weights = self.temporal_attention(lstm_outputs)
            features['attended'] = attended
            features['attention_weights'] = weights

        return features