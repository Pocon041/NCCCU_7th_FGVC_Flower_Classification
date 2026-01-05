"""
可视化DINOV3 backbone前向传播过程中的中间结果

功能:
1. DINOV3 backbone输出特征图 (3个stage)
2. 经过CBAM后的特征图 (最后一层)
3. 单独经过ELCA后的特征图
4. 空间注意力热力图
5. 通过Attention Cropper裁剪得到的局部图像
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from torchvision import transforms
from PIL import Image
import json
import os
import sys
from typing import Dict, List, Tuple

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 导入模型定义
from model import MaxViTWithFPN, CBAM, ExtremeLocalChannelAttention, AttentionCropper
import timm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class AttentionVisualizer:
    """注意力可视化器"""
    
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.eval()
        
        # 用于存储中间结果
        self.intermediate_results = {
            'backbone_features': [],      # Backbone输出的原始特征 (3个stage)
            'elca_features': [],          # 经过ELCA后的特征
            'cbam_features': [],          # 经过CBAM后的特征
            'spatial_attention_map': None,  # 空间注意力图
            'cropped_images': []          # 裁剪后的局部图像
        }
        
        # 注册hooks（当前已禁用，因为我们在visualize中手动提取特征）
        self._register_hooks()
    
    def _register_hooks(self):
        """注册前向传播钩子
        
        注意：对于标准PyTorch模型，我们已经在visualize方法中手动提取所有特征，
        所以hook主要用于调试目的。我们在hook中添加安全检查以避免错误。
        """
        # TorchScript模型不支持hooks，跳过注册
        if isinstance(self.model, torch.jit.ScriptModule):
            print("⚠️  检测到TorchScript模型，跳过hook注册（将使用手动提取方式）")
            return
        
        # 对于标准PyTorch模型，我们不注册hook，因为我们会在visualize中手动提取
        # 这样可以避免hook和手动提取之间的冲突
        # 如果需要使用hook，可以取消下面的return
        return
        
        def make_hook(name):
            def hook_fn(module, input, output):
                # 安全检查：确保键存在
                if name not in self.intermediate_results:
                    self.intermediate_results[name] = []
                # 只保存第一个batch的第一个样本 (batch=0)
                if isinstance(output, torch.Tensor):
                    self.intermediate_results[name].append(output[0].detach().cpu())
                elif isinstance(output, tuple):
                    # 如果输出是元组，保存第一个元素
                    if isinstance(output[0], torch.Tensor):
                        self.intermediate_results[name].append(output[0][0].detach().cpu())
            return hook_fn
        
        # Hook backbone的输出
        if hasattr(self.model, 'backbone'):
            # 对于timm模型，需要hook features_only的输出
            try:
                self.model.backbone.register_forward_hook(
                    lambda m, i, o: self._handle_backbone_output(o)
                )
            except RuntimeError as e:
                print(f"⚠️  无法注册backbone hook: {e}")
        
        # Hook CBAM模块 (在MVALClassifier中)
        if hasattr(self.model, 'mval_classifier'):
            try:
                for i, cbam_module in enumerate(self.model.mval_classifier.cbam_modules):
                    # 初始化hook需要的键
                    hook_name = f'elca_features_{i}'
                    if hook_name not in self.intermediate_results:
                        self.intermediate_results[hook_name] = []
                    # Hook ELCA (channel attention)的输出
                    cbam_module.channel_attention.register_forward_hook(
                        make_hook(hook_name)
                    )
                    # Hook CBAM的完整输出 (最后一层)
                    if i == len(self.model.mval_classifier.cbam_modules) - 1:
                        cbam_module.register_forward_hook(
                            lambda m, i, o: self._handle_cbam_output(m, i, o, is_last=True)
                        )
                    else:
                        cbam_module.register_forward_hook(
                            lambda m, i, o: self._handle_cbam_output(m, i, o, is_last=False)
                        )
            except (RuntimeError, AttributeError) as e:
                print(f"⚠️  无法注册CBAM hook: {e}")
    
    def _handle_backbone_output(self, output):
        """处理backbone的输出"""
        # timm的features_only返回列表，取最后3个stage
        if isinstance(output, (list, tuple)):
            features_list = output[-3:]
            # 只保存第一个batch
            for feat in features_list:
                self.intermediate_results['backbone_features'].append(
                    feat[0].detach().cpu() if feat is not None else None
                )
        else:
            self.intermediate_results['backbone_features'].append(
                output[0].detach().cpu() if output is not None else None
            )
    
    def _handle_cbam_output(self, module, input, output, is_last=False):
        """处理CBAM的输出"""
        if is_last:
            # 最后一层可能返回(spatial_map)或者(feature, spatial_map)
            if isinstance(output, tuple):
                feat, spatial_map = output
                self.intermediate_results['cbam_features'].append(feat[0].detach().cpu())
                self.intermediate_results['spatial_attention_map'] = spatial_map[0].detach().cpu()
            else:
                self.intermediate_results['cbam_features'].append(output[0].detach().cpu())
        else:
            if isinstance(output, tuple):
                feat = output[0]
                self.intermediate_results['cbam_features'].append(feat[0].detach().cpu())
            else:
                self.intermediate_results['cbam_features'].append(output[0].detach().cpu())
    
    def visualize(self, image_path: str, output_dir: str = './visualizations'):
        """可视化单张图像"""
        # 清空之前的结果
        self._clear_results()
        
        # 加载图像
        transform = transforms.Compose([
            transforms.Resize(512),
            transforms.CenterCrop(448),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image = Image.open(image_path).convert('RGB')
        original_image = np.array(image.resize((448, 448)))
        image_tensor = transform(image).unsqueeze(0).to(self.device)
        
        # 前向传播 (获取注意力图)
        with torch.no_grad():
            # 对于TorchScript模型，需要不同的处理方式
            if isinstance(self.model, torch.jit.ScriptModule):
                # TorchScript模型无法直接提取中间结果
                print("⚠️  警告: TorchScript模型不支持中间结果提取")
                print("   尝试使用模型内部方法...")
                
                # 尝试检查模型是否有可访问的内部方法
                try:
                    # 尝试调用_forward_backbone方法（如果模型支持）
                    if hasattr(self.model, '_forward_backbone'):
                        features_list = self.model._forward_backbone(image_tensor)
                        self.intermediate_results['backbone_features'] = [
                            f[0].detach().cpu() for f in features_list
                        ]
                        
                        # 尝试获取注意力图
                        if hasattr(self.model, 'mval_classifier'):
                            if hasattr(self.model.mval_classifier, 'forward'):
                                _, spatial_map = self.model.mval_classifier.forward(
                                    features_list, 
                                    return_attention=True
                                )
                                self.intermediate_results['spatial_attention_map'] = spatial_map[0].detach().cpu()
                                
                                # 尝试提取ELCA和CBAM特征
                                elca_features = []
                                cbam_features = []
                                if hasattr(self.model.mval_classifier, 'cbam_modules'):
                                    for i, feat in enumerate(features_list):
                                        cbam_module = self.model.mval_classifier.cbam_modules[i]
                                        # ELCA输出
                                        if hasattr(cbam_module, 'channel_attention'):
                                            elca_out = cbam_module.channel_attention(feat)
                                            elca_features.append(elca_out[0].detach().cpu())
                                            # CBAM完整输出
                                            if i == len(features_list) - 1:
                                                cbam_out, _ = cbam_module(elca_out, return_attention_map=True)
                                                cbam_features.append(cbam_out[0].detach().cpu())
                                            else:
                                                cbam_out = cbam_module(elca_out)
                                                cbam_features.append(cbam_out[0].detach().cpu())
                                
                                self.intermediate_results['elca_features'] = elca_features
                                self.intermediate_results['cbam_features'] = cbam_features
                                
                                # 尝试裁剪图像
                                if hasattr(self.model, 'attention_cropper') and spatial_map is not None:
                                    import inspect
                                    cropper_forward = self.model.attention_cropper.forward
                                    if 'crop_scales' in inspect.signature(cropper_forward).parameters:
                                        crop_scales = [0.6, 0.4]
                                        cropped_images = self.model.attention_cropper(
                                            image_tensor, 
                                            spatial_map, 
                                            crop_scales=crop_scales
                                        )
                                    else:
                                        cropped_images = self.model.attention_cropper(image_tensor, spatial_map)
                                    
                                    self.intermediate_results['cropped_images'] = [
                                        crop[0].detach().cpu() for crop in cropped_images
                                    ]
                    else:
                        print("✗ 无法提取中间结果，TorchScript模型不支持hook和内部方法访问")
                        print("   建议使用标准PyTorch模型（.pth格式）而不是TorchScript模型（.pt格式）")
                        return
                except Exception as e:
                    print(f"✗ 提取中间结果失败: {e}")
                    print("   建议使用标准PyTorch模型（.pth格式）而不是TorchScript模型（.pt格式）")
                    import traceback
                    traceback.print_exc()
                    return
            
            # 标准PyTorch模型 - 可以提取中间结果
            # 获取backbone特征
            features_list = self.model._forward_backbone(image_tensor)
            
            # 保存backbone特征
            self.intermediate_results['backbone_features'] = [
                f[0].detach().cpu() for f in features_list
            ]
            
            # 获取空间注意力图 (最后一层)，同时获取logits用于诊断
            try:
                _, spatial_map, spatial_logits = self.model.mval_classifier.forward(
                    features_list, 
                    return_attention=True,
                    return_raw_logits=True
                )
                # 诊断信息
                logits_min = spatial_logits[0].min().item()
                logits_max = spatial_logits[0].max().item()
                logits_mean = spatial_logits[0].mean().item()
                logits_std = spatial_logits[0].std().item()
                print(f"  空间注意力logits统计: min={logits_min:.3f}, max={logits_max:.3f}, mean={logits_mean:.3f}, std={logits_std:.3f}")
                
                # 检查是否需要使用logits进行可视化
                att_min = spatial_map[0].min().item()
                att_max = spatial_map[0].max().item()
                att_std = spatial_map[0].std().item()
                
                # 如果sigmoid后的值几乎全是1.0，使用logits进行可视化
                if att_std < 0.01 and logits_std > 0.01:
                    print(f"  ⚠️  检测到sigmoid饱和，使用logits进行可视化（保留真实差异）")
                    # 对logits进行归一化用于可视化
                    logits_normalized = (spatial_logits[0] - logits_min) / (logits_max - logits_min + 1e-8)
                    # 使用logits代替sigmoid后的值
                    spatial_map = logits_normalized.unsqueeze(0)
                
                self.intermediate_results['spatial_attention_map'] = spatial_map[0].detach().cpu()
            except:
                # 如果新代码不可用，使用旧方法
                _, spatial_map = self.model.mval_classifier.forward(
                    features_list, 
                    return_attention=True
                )
                self.intermediate_results['spatial_attention_map'] = spatial_map[0].detach().cpu()
            
            # 手动提取ELCA和CBAM特征
            elca_features = []
            cbam_features = []
            for i, feat in enumerate(features_list):
                cbam_module = self.model.mval_classifier.cbam_modules[i]
                # ELCA输出
                elca_out = cbam_module.channel_attention(feat)
                elca_features.append(elca_out[0].detach().cpu())
                # CBAM完整输出
                if i == len(features_list) - 1:
                    cbam_out, _ = cbam_module(elca_out, return_attention_map=True)
                    cbam_features.append(cbam_out[0].detach().cpu())
                else:
                    cbam_out = cbam_module(elca_out)
                    cbam_features.append(cbam_out[0].detach().cpu())
            
            self.intermediate_results['elca_features'] = elca_features
            self.intermediate_results['cbam_features'] = cbam_features
            
            # 裁剪图像 (使用多尺度裁剪)
            # 检查AttentionCropper是否支持crop_scales参数
            import inspect
            cropper_forward = self.model.attention_cropper.forward
            if 'crop_scales' in inspect.signature(cropper_forward).parameters:
                crop_scales = [0.6, 0.4]
                cropped_images = self.model.attention_cropper(
                    image_tensor, 
                    spatial_map, 
                    crop_scales=crop_scales
                )
            else:
                # 旧版本不支持crop_scales参数
                cropped_images = self.model.attention_cropper(image_tensor, spatial_map)
            
            self.intermediate_results['cropped_images'] = [
                crop[0].detach().cpu() for crop in cropped_images
            ]
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 可视化
        self._plot_visualizations(original_image, output_dir, os.path.basename(image_path))
    
    def _clear_results(self):
        """清空结果"""
        self.intermediate_results = {
            'backbone_features': [],
            'elca_features': [],
            'cbam_features': [],
            'spatial_attention_map': None,
            'cropped_images': []
        }
    
    def _plot_visualizations(self, original_image: np.ndarray, output_dir: str, image_name: str):
        """绘制可视化结果"""
        # 反归一化函数
        def denormalize(tensor):
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            return tensor * std + mean
        
        # 创建多个子图：12个子图，排列成3行4列
        fig = plt.figure(figsize=(24, 18))
        
        # 1. 原始图像
        ax1 = plt.subplot(3, 4, 1)
        ax1.imshow(original_image)
        ax1.set_title('原始图像', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # 2. Backbone特征 (最后一层, 通道平均)
        if len(self.intermediate_results['backbone_features']) > 0:
            backbone_feat = self.intermediate_results['backbone_features'][-1]  # 最后一层
            backbone_vis = backbone_feat.mean(dim=0).numpy()
            ax2 = plt.subplot(3, 4, 2)
            im2 = ax2.imshow(backbone_vis, cmap='viridis')
            ax2.set_title('Backbone特征图\n(最后一层, 通道平均)', fontsize=12, fontweight='bold')
            ax2.axis('off')
            plt.colorbar(im2, ax=ax2, fraction=0.046)
        
        # 3. ELCA特征 (最后一层, 通道平均)
        if len(self.intermediate_results['elca_features']) > 0:
            elca_feat = self.intermediate_results['elca_features'][-1]
            elca_vis = elca_feat.mean(dim=0).numpy()
            ax3 = plt.subplot(3, 4, 3)
            im3 = ax3.imshow(elca_vis, cmap='hot')
            ax3.set_title('ELCA特征图\n(通道注意力后, 通道平均)', fontsize=12, fontweight='bold')
            ax3.axis('off')
            plt.colorbar(im3, ax=ax3, fraction=0.046)
        
        # 4. CBAM特征 (最后一层, 通道平均)
        if len(self.intermediate_results['cbam_features']) > 0:
            cbam_feat = self.intermediate_results['cbam_features'][-1]
            cbam_vis = cbam_feat.mean(dim=0).numpy()
            ax4 = plt.subplot(3, 4, 4)
            im4 = ax4.imshow(cbam_vis, cmap='plasma')
            ax4.set_title('CBAM特征图\n(通道+空间注意力后, 通道平均)', fontsize=12, fontweight='bold')
            ax4.axis('off')
            plt.colorbar(im4, ax=ax4, fraction=0.046)
        
        # 5. 空间注意力热力图 (叠加在原图上)
        if self.intermediate_results['spatial_attention_map'] is not None:
            att_map = self.intermediate_results['spatial_attention_map']
            
            # 确保注意力图是正确的维度 [1, H, W] 或 [H, W]
            # 如果是 [1, 1, H, W]，先squeeze到 [H, W]
            # 如果是 [1, H, W]，先squeeze到 [H, W]
            if att_map.dim() == 4:  # [1, 1, H, W]
                att_map = att_map.squeeze()
            elif att_map.dim() == 3:  # [1, H, W]
                att_map = att_map.squeeze(0)
            # 现在应该是 [H, W]
            
            # 转换为 [1, 1, H, W] 用于interpolate
            att_map_4d = att_map.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
            
            # 上采样到原图尺寸
            att_map_resized = F.interpolate(
                att_map_4d,
                size=(448, 448),
                mode='bilinear',
                align_corners=False
            ).squeeze().numpy()  # [448, 448]
            
            # 对注意力图进行归一化处理，增强对比度
            # 由于sigmoid后值域在[0,1]，可能集中在某个小范围内（如0.99-1.0）
            # 需要更激进的方法来增强对比度
            att_min = att_map_resized.min()
            att_max = att_map_resized.max()
            att_range = att_max - att_min
            att_mean = att_map_resized.mean()
            att_std = att_map_resized.std()
            
            print(f"  注意力图统计: min={att_min:.6f}, max={att_max:.6f}, mean={att_mean:.6f}, std={att_std:.6f}")
            
            # 尝试使用反sigmoid（logit）来恢复原始差异（如果sigmoid压扁了差异）
            # logit: log(p / (1-p))
            # 但要小心，如果值太接近0或1，logit会趋向无穷
            att_map_logit = None
            if att_range < 0.1 and att_min > 0.01 and att_max < 0.99:
                # 如果值在合理的范围内，尝试logit变换
                try:
                    eps = 1e-8
                    att_clipped = np.clip(att_map_resized, eps, 1 - eps)
                    att_map_logit = np.log(att_clipped / (1 - att_clipped))
                    logit_std = att_map_logit.std()
                    print(f"  尝试logit变换: std={logit_std:.6f}")
                    if logit_std > att_std * 10:  # 如果logit变换显著增强了差异
                        # 使用logit变换后的值
                        att_map_for_norm = att_map_logit
                    else:
                        att_map_for_norm = att_map_resized
                except:
                    att_map_for_norm = att_map_resized
            else:
                att_map_for_norm = att_map_resized
            
            # 如果数值范围非常小（几乎均匀），使用多种方法增强对比度
            if att_range < 1e-5:
                # 如果范围极小（接近0），说明注意力图完全均匀
                print("  ⚠️  警告: 注意力图几乎完全均匀，无法显示差异")
                att_map_normalized = np.ones_like(att_map_resized) * 0.5  # 显示为中性色
            elif att_range < 0.01:
                # 使用非常激进的百分位数归一化（0.1%和99.9%）
                p01 = np.percentile(att_map_for_norm, 0.1)
                p999 = np.percentile(att_map_for_norm, 99.9)
                att_map_normalized = np.clip((att_map_for_norm - p01) / (p999 - p01 + 1e-10), 0, 1)
                print(f"  使用激进归一化 (0.1%-99.9%): [{p01:.6f}, {p999:.6f}]")
            elif att_range < 0.1:
                # 使用百分位数归一化（1%和99%）
                p1 = np.percentile(att_map_for_norm, 1)
                p99 = np.percentile(att_map_for_norm, 99)
                att_map_normalized = np.clip((att_map_for_norm - p1) / (p99 - p1 + 1e-8), 0, 1)
                print(f"  使用百分位数归一化 (1%-99%): [{p1:.6f}, {p99:.6f}]")
            else:
                # 正常min-max归一化
                att_min_norm = att_map_for_norm.min()
                att_max_norm = att_map_for_norm.max()
                att_map_normalized = (att_map_for_norm - att_min_norm) / (att_max_norm - att_min_norm + 1e-8)
            
            # 如果归一化后仍然几乎均匀，尝试使用幂变换增强对比度
            if att_map_normalized.std() < 0.01:
                # 使用幂变换增强对比度
                att_map_normalized = np.power(att_map_normalized, 0.3)  # 更强的幂变换
                print("  应用幂变换增强对比度")
            
            # 使用更明显的颜色映射
            ax5 = plt.subplot(3, 4, 5)
            ax5.imshow(original_image)
            im5 = ax5.imshow(att_map_normalized, cmap='hot', alpha=0.6, interpolation='bilinear', vmin=0, vmax=1)
            ax5.set_title('空间注意力热力图\n(叠加在原图上)', fontsize=12, fontweight='bold')
            ax5.axis('off')
            plt.colorbar(im5, ax=ax5, fraction=0.046)
            
            # 6. 纯注意力热力图（使用归一化后的版本）
            ax6 = plt.subplot(3, 4, 6)
            im6 = ax6.imshow(att_map_normalized, cmap='hot', interpolation='bilinear', vmin=0, vmax=1)
            
            # 显示更多信息：原始范围和归一化后的统计信息
            att_std = att_map_resized.std()
            norm_std = att_map_normalized.std()
            title = f'空间注意力热力图\n(原始: [{att_min:.4f}, {att_max:.4f}], std={att_std:.6f})'
            if norm_std > 0.01:
                title += f'\n归一化后std={norm_std:.3f}'
            ax6.set_title(title, fontsize=10, fontweight='bold')
            ax6.axis('off')
            plt.colorbar(im6, ax=ax6, fraction=0.046)
        
        # 7-8. 裁剪后的局部图像
        if len(self.intermediate_results['cropped_images']) >= 2:
            for idx, cropped_tensor in enumerate(self.intermediate_results['cropped_images']):
                cropped_denorm = denormalize(cropped_tensor)
                cropped_np = cropped_denorm.clamp(0, 1).permute(1, 2, 0).numpy()
                
                ax = plt.subplot(3, 4, 7 + idx)
                ax.imshow(cropped_np)
                scale = 0.6 if idx == 0 else 0.4
                ax.set_title(f'裁剪局部图像 {idx+1}\n(裁剪尺度: {scale})', fontsize=12, fontweight='bold')
                ax.axis('off')
        
        # 9-11. 多尺度特征对比 (3个stage的backbone特征，只显示前3个)
        if len(self.intermediate_results['backbone_features']) >= 3:
            for idx in range(min(3, len(self.intermediate_results['backbone_features']))):
                feat = self.intermediate_results['backbone_features'][idx]
                feat_vis = feat.mean(dim=0).numpy()
                ax = plt.subplot(3, 4, 9 + idx)
                im = ax.imshow(feat_vis, cmap='viridis')
                ax.set_title(f'Backbone Stage {idx+1}\n(通道平均)', fontsize=10, fontweight='bold')
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046)
        
        # 12. 如果只有2个裁剪图像，显示ELCA特征的一个通道
        if len(self.intermediate_results['cropped_images']) == 2:
            if len(self.intermediate_results['elca_features']) > 0:
                elca_feat = self.intermediate_results['elca_features'][-1]
                # 选择激活最强的通道
                channel_activations = elca_feat.mean(dim=(1, 2))
                top_channel = channel_activations.argmax().item()
                
                ax = plt.subplot(3, 4, 12)
                im = ax.imshow(elca_feat[top_channel].numpy(), cmap='hot')
                ax.set_title(f'ELCA 最强通道 {top_channel}', fontsize=10, fontweight='bold')
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046)
        
        plt.tight_layout()
        
        # 保存图像
        output_path = os.path.join(output_dir, f'{os.path.splitext(image_name)[0]}_visualization.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ 可视化结果已保存到: {output_path}")
        plt.close()


def load_model(model_path='../model/best_model.pth', config_path='../model/config.json'):
    """加载模型"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    num_classes = config['num_classes']
    stage_dims = config.get('stage_dims', [768, 768, 768])
    
    # 根据文件扩展名决定加载方式
    is_torchscript = model_path.endswith('.pt') and not model_path.endswith('.pth')
    
    # 如果是.pth文件，直接加载标准PyTorch模型
    # 如果是.pt文件，先尝试TorchScript，失败则加载标准PyTorch
    if is_torchscript:
        # 尝试加载TorchScript模型
        try:
            print(f"尝试加载TorchScript模型: {model_path}")
            model = torch.jit.load(model_path, map_location=device)
            model.eval()
            print("✓ TorchScript模型加载成功")
            return model, config, device
        except Exception as e:
            print(f"TorchScript加载失败: {e}")
            print("尝试加载标准PyTorch模型...")
    
    # 加载标准PyTorch模型
    try:
        print(f"正在加载标准PyTorch模型: {model_path}")
        
        # 创建backbone
        base_model = timm.create_model(
            'timm/vit_base_patch16_dinov3.lvd1689m',
            pretrained=False,
            features_only=True,
            img_size=448
        )
        
        # 创建完整模型
        model = MaxViTWithFPN(
            base_model,
            num_classes,
            fusion_dim=768,
            use_timm=True,
            stage_dims=stage_dims,
            num_parts=2,
            img_size=448,
            use_mval=True
        )
        
        # 加载权重
        print(f"正在加载模型权重...")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # 尝试不同的权重加载方式
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print("  - 使用 'model_state_dict' 加载权重")
        elif isinstance(checkpoint, dict) and any(k.startswith('backbone') or k.startswith('mval_classifier') for k in checkpoint.keys()):
            model.load_state_dict(checkpoint, strict=False)
            print("  - 直接加载state_dict")
        else:
            # 尝试作为完整的state_dict加载
            try:
                model.load_state_dict(checkpoint, strict=False)
                print("  - 作为state_dict加载")
            except:
                print("  - 尝试其他加载方式...")
                # 如果还是失败，尝试查找是否有其他键
                if 'model' in checkpoint:
                    model.load_state_dict(checkpoint['model'], strict=False)
                    print("  - 使用 'model' 键加载权重")
                else:
                    raise ValueError("无法识别的checkpoint格式")
        
        model.to(device)
        model.eval()
        
        # 检查并修复空间注意力权重（如果权重过大导致sigmoid饱和）
        if hasattr(model, 'mval_classifier'):
            fixed_count = 0
            weight_info = []
            for i, cbam_module in enumerate(model.mval_classifier.cbam_modules):
                if hasattr(cbam_module, 'spatial_attention'):
                    spatial_conv = cbam_module.spatial_attention.conv
                    weight_max = spatial_conv.weight.abs().max().item()
                    weight_mean = spatial_conv.weight.abs().mean().item()
                    weight_info.append((i+1, weight_max, weight_mean))
                    
                    # 降低阈值，如果权重较大（>3.0）就可能饱和
                    if weight_max > 3.0:
                        print(f"  ⚠️  检测到空间注意力权重较大 (Stage {i+1}, max={weight_max:.2f}, mean={weight_mean:.2f})")
                        # 更激进的修复：直接缩放权重
                        with torch.no_grad():
                            spatial_conv.weight.data = spatial_conv.weight.data / (weight_max / 2.0 + 1e-8)
                        print(f"    已缩放空间注意力模块 {i+1} 的权重 (缩小 {weight_max/2.0:.2f} 倍)")
                        fixed_count += 1
            
            if fixed_count > 0:
                print(f"  ✓ 已修复 {fixed_count} 个空间注意力模块的权重")
            else:
                # 打印权重信息用于诊断
                print(f"  空间注意力权重信息:")
                for stage, w_max, w_mean in weight_info:
                    print(f"    Stage {stage}: max={w_max:.3f}, mean={w_mean:.3f}")
                
                # 检查当前权重是否会导致饱和
                test_input = torch.randn(1, 768, 28, 28).to(device)
                with torch.no_grad():
                    try:
                        _, test_att, test_logits = model.mval_classifier.cbam_modules[-1](
                            test_input.unsqueeze(0), return_attention_map=True, return_raw_logits=True
                        )
                        att_std = test_att.std().item()
                        logits_mean_abs = test_logits.abs().mean().item()
                        logits_max = test_logits.abs().max().item()
                        
                        print(f"  测试输出: att_std={att_std:.6f}, logits_mean_abs={logits_mean_abs:.2f}, logits_max={logits_max:.2f}")
                        
                        if att_std < 0.01 and logits_max > 3.0:
                            print(f"  ⚠️  检测到空间注意力饱和 (std={att_std:.6f}, logits_max={logits_max:.2f})")
                            print(f"     正在应用权重缩放修复...")
                            # 对最后一个stage进行修复
                            spatial_conv = model.mval_classifier.cbam_modules[-1].spatial_attention.conv
                            with torch.no_grad():
                                spatial_conv.weight.data = spatial_conv.weight.data / (logits_max / 2.0 + 1e-8)
                            print(f"     已修复")
                    except Exception as e:
                        print(f"  测试失败: {e}")
        
        print("✓ 标准PyTorch模型加载成功")
        print(f"  - 模型类型: {type(model)}")
        print(f"  - 设备: {device}")
        return model, config, device
    
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        raise


def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("用法: python visualize_attention.py <图像路径> [模型路径] [输出目录]")
        print("示例: python visualize_attention.py ../164/001.jpg")
        print("      python visualize_attention.py ../164/001.jpg ../model/best_model.pt ./visualizations")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else '../model/best_model.pth'
    output_dir = sys.argv[3] if len(sys.argv) > 3 else './visualizations'
    config_path = '../model/config.json'
    
    print("="*60)
    print("🌸 DINOV3-AFM 注意力可视化工具")
    print("="*60)
    print(f"图像路径: {image_path}")
    print(f"模型路径: {model_path}")
    print(f"输出目录: {output_dir}")
    print("="*60)
    
    # 检查图像文件
    if not os.path.exists(image_path):
        print(f"✗ 错误: 图像文件不存在: {image_path}")
        sys.exit(1)
    
    # 加载模型
    try:
        model, config, device = load_model(model_path, config_path)
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        sys.exit(1)
    
    # 创建可视化器
    visualizer = AttentionVisualizer(model, device)
    
    # 执行可视化
    try:
        visualizer.visualize(image_path, output_dir)
        print("✓ 可视化完成!")
    except Exception as e:
        print(f"✗ 可视化失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

