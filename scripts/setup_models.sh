#!/bin/bash
# 模型设置脚本

echo "======================================"
echo "Driver Behavior Detection - Model Setup"
echo "======================================"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 创建模型目录
MODELS_DIR="models"
mkdir -p $MODELS_DIR

echo -e "${YELLOW}Creating models directory: $MODELS_DIR${NC}"

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Python3 not found. Please install Python 3.7 or higher.${NC}"
    exit 1
fi

# 检查必要的Python包
echo -e "${YELLOW}Checking Python dependencies...${NC}"
python3 -c "import requests" 2>/dev/null
if [ $? -ne 0 ]; then
    echo -e "${YELLOW}Installing requests package...${NC}"
    pip install requests
fi

python3 -c "import tqdm" 2>/dev/null
if [ $? -ne 0 ]; then
    echo -e "${YELLOW}Installing tqdm package...${NC}"
    pip install tqdm
fi

# 菜单函数
show_menu() {
    echo -e "\n${GREEN}Model Setup Menu:${NC}"
    echo "1) List available models"
    echo "2) Download specific model"
    echo "3) Download all models"
    echo "4) Check existing models"
    echo "5) Verify model integrity"
    echo "6) Use lightweight model (MobileNet)"
    echo "7) Use high-accuracy model (ResNet50)"
    echo "8) Exit"
    echo -n "Enter choice [1-8]: "
}

# 检查模型文件
check_models() {
    echo -e "\n${YELLOW}Checking existing models...${NC}"

    if [ -f "$MODELS_DIR/driver_behavior_resnet50.pth" ]; then
        size=$(ls -lh "$MODELS_DIR/driver_behavior_resnet50.pth" | awk '{print $5}')
        echo -e "${GREEN}✓ ResNet50 model found (size: $size)${NC}"
    else
        echo -e "${RED}✗ ResNet50 model not found${NC}"
    fi

    if [ -f "$MODELS_DIR/driver_behavior_mobilenet.pth" ]; then
        size=$(ls -lh "$MODELS_DIR/driver_behavior_mobilenet.pth" | awk '{print $5}')
        echo -e "${GREEN}✓ MobileNet model found (size: $size)${NC}"
    else
        echo -e "${RED}✗ MobileNet model not found${NC}"
    fi

    if [ -f "$MODELS_DIR/best_model.pth" ]; then
        size=$(ls -lh "$MODELS_DIR/best_model.pth" | awk '{print $5}')
        echo -e "${GREEN}✓ Best model found (size: $size)${NC}"
    else
        echo -e "${RED}✗ Best model not found${NC}"
    fi
}

# 验证模型完整性
verify_models() {
    echo -e "\n${YELLOW}Verifying model integrity...${NC}"

    # 使用Python脚本验证
    python3 - << EOF
import torch
import os
from pathlib import Path

models_dir = Path("$MODELS_DIR")
for model_file in models_dir.glob("*.pth"):
    try:
        print(f"Checking {model_file.name}...")
        checkpoint = torch.load(model_file, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            print(f"  ✓ Contains model_state_dict")
        if 'epoch' in checkpoint:
            print(f"  ✓ Epoch: {checkpoint['epoch']}")
        if 'accuracy' in checkpoint:
            print(f"  ✓ Accuracy: {checkpoint['accuracy']:.2f}%")
        print(f"  ✓ {model_file.name} is valid")
    except Exception as e:
        print(f"  ✗ {model_file.name} is corrupted: {e}")
EOF
}

# 主循环
while true; do
    show_menu
    read choice

    case $choice in
        1)
            echo -e "\n${YELLOW}Listing available models...${NC}"
            python3 scripts/download_models.py list
            ;;
        2)
            echo -e "\n${YELLOW}Available models:${NC}"
            python3 scripts/download_models.py list
            echo -n "Enter model name to download: "
            read model_name
            python3 scripts/download_models.py download --model $model_name
            ;;
        3)
            echo -e "\n${YELLOW}Downloading all models...${NC}"
            python3 scripts/download_models.py download --all
            ;;
        4)
            check_models
            ;;
        5)
            verify_models
            ;;
        6)
            echo -e "\n${YELLOW}Setting up lightweight model (MobileNet)...${NC}"
            if [ ! -f "$MODELS_DIR/driver_behavior_mobilenet.pth" ]; then
                echo "Downloading MobileNet model..."
                python3 scripts/download_models.py download --model driver_behavior_mobilenet
            fi
            # 创建符号链接或复制为默认模型
            if [ -f "$MODELS_DIR/driver_behavior_mobilenet.pth" ]; then
                cp "$MODELS_DIR/driver_behavior_mobilenet.pth" "$MODELS_DIR/best_model.pth"
                echo -e "${GREEN}✓ MobileNet model set as default${NC}"
            fi
            ;;
        7)
            echo -e "\n${YELLOW}Setting up high-accuracy model (ResNet50)...${NC}"
            if [ ! -f "$MODELS_DIR/driver_behavior_resnet50.pth" ]; then
                echo "Downloading ResNet50 model..."
                python3 scripts/download_models.py download --model driver_behavior_resnet50
            fi
            # 创建符号链接或复制为默认模型
            if [ -f "$MODELS_DIR/driver_behavior_resnet50.pth" ]; then
                cp "$MODELS_DIR/driver_behavior_resnet50.pth" "$MODELS_DIR/best_model.pth"
                echo -e "${GREEN}✓ ResNet50 model set as default${NC}"
            fi
            ;;
        8)
            echo -e "\n${GREEN}Exiting...${NC}"
            exit 0
            ;;
        *)
            echo -e "${RED}Invalid choice. Please enter 1-8.${NC}"
            ;;
    esac

    echo -e "\nPress Enter to continue..."
    read
done