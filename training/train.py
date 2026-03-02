import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
from tqdm import tqdm
import numpy as np

from models.behavior_classifier import DriverBehaviorClassifier
from utils.data_loader import get_data_loaders
from config import MODEL_CONFIG


class Trainer:
    def __init__(self):
        self.device = torch.device(MODEL_CONFIG['device'])
        self.model = DriverBehaviorClassifier(
            num_classes=MODEL_CONFIG['num_classes']
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=MODEL_CONFIG['learning_rate']
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=5, factor=0.1
        )

        # 数据加载器
        self.train_loader, self.val_loader = get_data_loaders(
            'data/processed',
            batch_size=MODEL_CONFIG['batch_size']
        )

        # TensorBoard
        self.writer = SummaryWriter('runs/driver_behavior')

        # 训练记录
        self.best_val_acc = 0.0

    def train_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })

            # 记录到TensorBoard
            if batch_idx % 10 == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('train/loss', loss.item(), step)
                self.writer.add_scalar('train/acc',
                                       100. * correct / total, step)

        return running_loss / len(self.train_loader), 100. * correct / total

    def validate(self):
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in tqdm(self.val_loader, desc='Validation'):
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)

                val_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        val_loss /= len(self.val_loader)
        val_acc = 100. * correct / total

        # 记录到TensorBoard
        self.writer.add_scalar('val/loss', val_loss, self.current_epoch)
        self.writer.add_scalar('val/acc', val_acc, self.current_epoch)

        return val_loss, val_acc

    def train(self, epochs=MODEL_CONFIG['epochs']):
        for epoch in range(1, epochs + 1):
            self.current_epoch = epoch

            # 训练
            train_loss, train_acc = self.train_epoch(epoch)

            # 验证
            val_loss, val_acc = self.validate()

            # 学习率调度
            self.scheduler.step(val_loss)

            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_model('models/best_model.pth', epoch, val_acc)

            # 定期保存检查点
            if epoch % 10 == 0:
                self.save_model(f'models/checkpoint_epoch_{epoch}.pth',
                                epoch, val_acc)

            print(f'Epoch {epoch}: Train Loss: {train_loss:.4f}, '
                  f'Train Acc: {train_acc:.2f}%, '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

    def save_model(self, path, epoch, accuracy):
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'accuracy': accuracy,
            'config': MODEL_CONFIG
        }, path)
        print(f'Model saved to {path}')


if __name__ == '__main__':
    trainer = Trainer()
    trainer.train()