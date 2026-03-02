import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class DriverBehaviorDataset(Dataset):
    def __init__(self, data_dir, transform=None, sequence_length=16):
        self.data_dir = data_dir
        self.sequence_length = sequence_length
        self.transform = transform or self._get_default_transform()

        # 加载数据索引
        self.samples = []
        self.labels = []
        self._load_data()

    def _get_default_transform(self):
        return A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def _load_data(self):
        """加载数据集索引"""
        for class_idx, class_name in enumerate(os.listdir(self.data_dir)):
            class_path = os.path.join(self.data_dir, class_name)
            if not os.path.isdir(class_path):
                continue

            for video_name in os.listdir(class_path):
                video_path = os.path.join(class_path, video_name)
                self.samples.append(video_path)
                self.labels.append(class_idx)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path = self.samples[idx]
        label = self.labels[idx]

        # 加载视频帧
        frames = self._load_video_frames(video_path)

        # 应用数据增强
        if self.transform:
            frames = [self.transform(image=frame)['image'] for frame in frames]

        # 堆叠帧
        frames = torch.stack(frames)

        return frames, label

    def _load_video_frames(self, video_path):
        """从视频加载帧"""
        cap = cv2.VideoCapture(video_path)
        frames = []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < self.sequence_length:
            # 如果视频太短，重复最后一帧
            indices = list(range(total_frames)) + [total_frames - 1] * (self.sequence_length - total_frames)
        else:
            # 均匀采样
            indices = np.linspace(0, total_frames - 1, self.sequence_length, dtype=int)

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                # 如果读取失败，使用黑色帧
                frames.append(np.zeros((224, 224, 3), dtype=np.uint8))

        cap.release()
        return frames


def get_data_loaders(data_dir, batch_size=32, val_split=0.2):
    """创建数据加载器"""
    dataset = DriverBehaviorDataset(data_dir)

    # 分割训练集和验证集
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    return train_loader, val_loader