# ConvNeXt
import torch.nn as nn
from torchvision import models

def create_model(num_classes, pretrained=True):
    """
    创建并配置一个ConvNeXt模型。

    Args:
        num_classes (int): 输出类别的数量。
        pretrained (bool): 是否加载在ImageNet上预训练的权重。

    Returns:
        torch.nn.Module: 配置好的ConvNeXt模型。
    """
    # 使用ConvNeXt作为基础模型
    model = models.convnext_base(pretrained=pretrained)
    
    # 渐进式解冻 - 先冻结所有层
    for param in model.parameters():
        param.requires_grad = False
    
    # 替换分类头
    in_features = model.classifier[2].in_features
    
    # 添加更有效的正则化，包括Dropout
    model.classifier = nn.Sequential(
        model.classifier[0],  # AdaptiveAvgPool2d
        model.classifier[1],  # LayerNorm
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(in_features, num_classes)
    )
    
    # 只解冻最后几个block和分类头，以进行微调
    # 解冻最后20个参数层
    for param in list(model.features.parameters())[-20:]:
        param.requires_grad = True
    # 解冻整个分类器
    for param in model.classifier.parameters():
        param.requires_grad = True
        
    return model

# if __name__ == '__main__':
#     convnext = create_model(100,True)
#     print(convnext._get_name())
