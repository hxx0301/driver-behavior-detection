"""
自定义损失函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""

    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super().__init__()
        if alpha is not None:
            if isinstance(alpha, (list, np.ndarray)):
                self.alpha = torch.tensor(alpha, dtype=torch.float32)
            else:
                self.alpha = alpha
        else:
            self.alpha = None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha.to(inputs.device)[targets]
            else:
                alpha_t = self.alpha
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingLoss(nn.Module):
    """标签平滑损失"""

    def __init__(self, num_classes, smoothing=0.1, reduction='mean'):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.reduction = reduction
        self.confidence = 1.0 - smoothing

    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=-1)

        # 创建平滑标签
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), self.confidence)

        # 计算KL散度
        loss = torch.sum(-true_dist * log_probs, dim=-1)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinedLoss(nn.Module):
    """组合损失函数"""

    def __init__(self, num_classes, focal_alpha=None, focal_gamma=2,
                 label_smoothing=0.1, aux_weight=0.3, main_weight=1.0):
        super().__init__()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.smooth_loss = LabelSmoothingLoss(num_classes, smoothing=label_smoothing)
        self.aux_weight = aux_weight
        self.main_weight = main_weight
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, outputs, aux_outputs, targets):
        # 主损失
        loss_main = self.focal_loss(outputs, targets) + self.smooth_loss(outputs, targets)

        # 辅助损失
        loss_aux = self.ce_loss(aux_outputs, targets)

        # 组合损失
        total_loss = self.main_weight * loss_main + self.aux_weight * loss_aux

        return total_loss


class ContrastiveLoss(nn.Module):
    """对比损失 - 用于特征学习"""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        # 归一化特征
        features = F.normalize(features, dim=1)

        # 计算相似度矩阵
        similarity_matrix = torch.matmul(features, features.T) / self.temperature

        # 创建标签掩码
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float()

        # 去除对角线
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(mask.shape[0]).view(-1, 1).to(mask.device),
            0
        )
        mask = mask * logits_mask

        # 计算损失
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(dim=1, keepdim=True))

        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / mask.sum(dim=1)

        loss = -mean_log_prob_pos.mean()

        return loss