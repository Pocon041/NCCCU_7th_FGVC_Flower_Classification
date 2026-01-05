import torch.nn as nn
from torchvision import models

def create_model(num_classes, pretrained=True):
    """创建模型"""
    model = models.resnet34(pretrained=pretrained)
    
    # 冻结底层参数，微调高层
    for name, param in model.named_parameters():
        if 'layer3' in name or 'layer4' in name or 'fc' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    # 修改分类头
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def get_model_config():
    """获取模型配置"""
    return {
        'input_size': 224,
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225]
    }