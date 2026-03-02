# 模型下载和使用说明

## 模型概述

本项目提供多个预训练模型，用于驾驶行为检测：

| 模型名称 | 骨干网络 | 大小 | 准确率 | 适用场景 |
|---------|---------|------|--------|---------|
| driver_behavior_resnet50 | ResNet50 | 98 MB | 95.2% | 高精度要求 |
| driver_behavior_mobilenet | MobileNetV3 | 21 MB | 92.8% | 移动端/实时性 |
| driver_behavior_ensemble | Ensemble | 156 MB | 96.5% | 最佳准确率 |

## 快速开始

### 方法1：使用自动脚本（推荐）

```bash
# 给脚本添加执行权限
chmod +x scripts/setup_models.sh

# 运行设置脚本
./scripts/setup_models.sh