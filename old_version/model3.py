import torch
import torch.nn as nn
from torchvision.models import swin_v2_s, Swin_V2_S_Weights, convnext_base, ConvNeXt_Base_Weights

class GatedFusion(nn.Module):
    def __init__(self, swin_in_features, convnext_in_features, output_features=1024):
        super(GatedFusion, self).__init__()
        self.swin_proj = nn.Linear(swin_in_features, output_features)
        self.convnext_proj = nn.Linear(convnext_in_features, output_features)

        self.gate = nn.Sequential(
            nn.Linear(swin_in_features + convnext_in_features, output_features),
            nn.Sigmoid()
        )

    def forward(self, swin_features, convnext_features):
        swin_proj_features = self.swin_proj(swin_features)
        convnext_proj_features = self.convnext_proj(convnext_features)

        combined = torch.cat((swin_features, convnext_features), dim=1)
        gate_values = self.gate(combined)
        
        fused_features = swin_proj_features * gate_values + convnext_proj_features * (1 - gate_values)
        return fused_features

class DualBackbone(nn.Module):
    def __init__(self, num_classes):
        super(DualBackbone, self).__init__()
        # Load pre-trained Swin Transformer
        self.swin = swin_v2_s(weights=Swin_V2_S_Weights.DEFAULT)
        # Load pre-trained ConvNeXt
        self.convnext = convnext_base(weights=ConvNeXt_Base_Weights.DEFAULT)

        # Freeze parameters of both backbones initially
        for param in self.swin.parameters():
            param.requires_grad = False
        for param in self.convnext.parameters():
            param.requires_grad = False
            
        # Unfreeze last stages of both models
        # For Swin Transformer
        if hasattr(self.swin, 'features') and isinstance(self.swin.features, nn.Sequential):
            for param in self.swin.features[-3].parameters(): param.requires_grad = True
            for param in self.swin.features[-2].parameters(): param.requires_grad = True
            for param in self.swin.features[-1].parameters(): param.requires_grad = True

        # For ConvNeXt
        for param in list(self.convnext.features.parameters())[-20:]:
            param.requires_grad = True

        # Get the number of input features from both models
        swin_in_features = self.swin.head.in_features
        convnext_in_features = self.convnext.classifier[2].in_features

        # Remove the original classification heads
        self.swin.head = nn.Identity()
        self.convnext.classifier = nn.Identity()

        # Add pooling and flatten for ConvNeXt output
        self.convnext_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

        # Gated Fusion module
        fusion_output_features = 1024
        self.fusion = GatedFusion(swin_in_features, convnext_in_features, fusion_output_features)

        # New classification head
        self.classifier = nn.Sequential(
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(fusion_output_features, num_classes)
        )

    def forward(self, x):
        # Get features from both backbones
        swin_features = self.swin(x)
        convnext_features_map = self.convnext(x)
        
        # Process ConvNeXt features to be 2D
        convnext_features = self.convnext_head(convnext_features_map)
        
        # Fuse features
        fused_features = self.fusion(swin_features, convnext_features)
        
        # Pass through the new classifier
        output = self.classifier(fused_features)
        return output

