"""
热力图生成快速运行脚本

使用方法:
    python run_heatmap.py --image path/to/image.jpg --model path/to/model.pth
"""

import argparse
import torch
import sys
from pathlib import Path
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# 添加代码路径
sys.path.append('./code')

from heatmap_generator import HeatmapGenerator
from model import MaxViTWithFPN
import timm


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='生成模型热力图可视化')
    
    parser.add_argument('--image', type=str, required=True,
                       help='输入图像路径')
    parser.add_argument('--model', type=str, default='./model/best_model.pth',
                       help='模型权重路径')
    parser.add_argument('--output', type=str, default='heatmap_results',
                       help='输出目录')
    parser.add_argument('--num_classes', type=int, default=None,
                       help='类别数量（如果不指定，将从模型自动检测）')
    parser.add_argument('--device', type=str, default='cuda',
                       help='计算设备 (cuda/cpu)')
    parser.add_argument('--class_file', type=str, default=None,
                       help='类别名称文件路径（每行一个类别名）')
    parser.add_argument('--backbone', type=str, default='vit_base_patch16_224.dino',
                       help='Backbone模型名称')
    parser.add_argument('--img_size', type=int, default=448,
                       help='图像尺寸（训练时使用的尺寸）')
    
    # 可视化选项
    parser.add_argument('--attention_only', action='store_true',
                       help='只生成注意力热力图')
    parser.add_argument('--gradcam_only', action='store_true',
                       help='只生成Grad-CAM热力图')
    parser.add_argument('--crop_only', action='store_true',
                       help='只生成裁剪区域可视化')
    parser.add_argument('--weights_only', action='store_true',
                       help='只生成融合权重可视化')
    
    return parser.parse_args()


def load_class_names(class_file, num_classes):
    """
    加载类别名称
    
    参数:
        class_file: 类别名称文件路径
        num_classes: 类别数量
    
    返回:
        class_names: 类别名称列表
    """
    if class_file and Path(class_file).exists():
        with open(class_file, 'r', encoding='utf-8') as f:
            class_names = [line.strip() for line in f.readlines()]
        
        # 确保类别数量匹配
        if len(class_names) != num_classes:
            print(f"警告：类别文件中有{len(class_names)}个类别，但模型需要{num_classes}个类别")
            class_names = class_names[:num_classes]
            # 如果不够，补充默认名称
            class_names += [f'Class_{i}' for i in range(len(class_names), num_classes)]
        
        return class_names
    else:
        # 使用默认类别名称
        return [f'Class_{i}' for i in range(num_classes)]


def detect_num_classes(checkpoint):
    """
    从checkpoint自动检测类别数量
    
    参数:
        checkpoint: 模型checkpoint字典
    
    返回:
        num_classes: 类别数量
    """
    # 尝试从分类器的权重形状检测类别数
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # 查找分类器层
    for key in ['mval_classifier.global_classifier.weight', 
                'global_classifier.weight',
                'classifier.weight']:
        if key in state_dict:
            num_classes = state_dict[key].shape[0]
            print(f"从checkpoint检测到类别数: {num_classes}")
            return num_classes
    
    print("警告：无法从checkpoint检测类别数，使用默认值100")
    return 100


def create_model(num_classes, device, backbone_name='vit_base_patch16_224.dino', img_size=224):
    """
    创建模型
    
    参数:
        num_classes: 类别数量
        device: 计算设备
        backbone_name: backbone模型名称
        img_size: 图像尺寸
    
    返回:
        model: 模型实例
    """
    print(f"创建模型 (backbone: {backbone_name}, classes: {num_classes})...")
    
    # 创建backbone（关键：必须指定img_size以匹配训练时的配置）
    try:
        backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=0,
            features_only=True,
            out_indices=[9, 10, 11],
            img_size=img_size  # 指定图像尺寸，确保与训练时一致
        )
    except Exception as e:
        print(f"警告：创建{backbone_name}失败，尝试使用默认backbone")
        print(f"错误: {e}")
        # 尝试使用patch14作为后备
        backbone = timm.create_model(
            'vit_base_patch14_dinov2.lvd142m',
            pretrained=False,
            num_classes=0,
            features_only=True,
            out_indices=[9, 10, 11],
            img_size=img_size
        )
    
    # 创建完整模型（img_size必须与训练时一致）
    model = MaxViTWithFPN(
        base_model=backbone,
        num_classes=num_classes,
        fusion_dim=768,
        use_timm=True,
        stage_dims=[768, 768, 768],
        num_parts=2,
        img_size=img_size,  # 使用传入的img_size（默认448）
        use_mval=True
    )
    
    model.to(device)
    model.eval()
    
    return model


def main():
    """主函数"""
    args = parse_args()
    
    # 检查图像路径
    if not Path(args.image).exists():
        print(f"错误：图像文件不存在: {args.image}")
        return
    
    # 检查模型路径
    if not Path(args.model).exists():
        print(f"错误：模型文件不存在: {args.model}")
        return
    
    # 设置设备
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("警告：CUDA不可用，切换到CPU")
        device = 'cpu'
    
    print(f"\n{'='*60}")
    print(f"热力图生成器")
    print(f"{'='*60}")
    print(f"图像路径: {args.image}")
    print(f"模型路径: {args.model}")
    print(f"输出目录: {args.output}")
    print(f"计算设备: {device}")
    print(f"{'='*60}\n")
    
    # 加载checkpoint以检测参数
    print("加载checkpoint...")
    checkpoint = torch.load(args.model, map_location=device)
    
    # 自动检测类别数（如果未指定）
    num_classes = args.num_classes
    if num_classes is None:
        num_classes = detect_num_classes(checkpoint)
    
    # 创建模型
    model = create_model(num_classes, device, args.backbone, args.img_size)
    
    # 加载模型权重
    print("加载模型权重...")
    
    # 处理不同的checkpoint格式
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # 尝试加载权重，使用strict=False以忽略不匹配的键
    try:
        model.load_state_dict(state_dict, strict=True)
        print("模型权重加载成功（严格模式）")
    except RuntimeError as e:
        print(f"严格模式加载失败，尝试宽松模式...")
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print(f"  - 缺失的键数量: {len(missing_keys)}")
        print(f"  - 多余的键数量: {len(unexpected_keys)}")
        if missing_keys:
            print(f"  - 部分缺失键: {missing_keys[:5]}...")
        print("模型权重加载成功（宽松模式）")
    
    print("模型加载成功！\n")
    
    # 加载类别名称
    class_names = load_class_names(args.class_file, num_classes)
    
    # 创建热力图生成器（传递图像尺寸）
    generator = HeatmapGenerator(model, device=device, img_size=args.img_size)
    
    # 创建输出目录
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    
    image_name = Path(args.image).stem
    
    # 根据选项生成不同的可视化
    if args.attention_only:
        print("生成注意力热力图...")
        save_path = output_dir / f"{image_name}_attention.png"
        generator.generate_attention_heatmap(args.image, save_path=save_path)
    
    elif args.gradcam_only:
        print("生成Grad-CAM热力图...")
        save_path = output_dir / f"{image_name}_gradcam.png"
        try:
            generator.generate_gradcam_heatmap(
                args.image,
                target_layer_name='mval_classifier.cbam_modules.2',
                save_path=save_path
            )
        except Exception as e:
            print(f"Grad-CAM生成失败: {e}")
    
    elif args.crop_only:
        print("生成裁剪区域可视化...")
        save_path = output_dir / f"{image_name}_crops.png"
        generator.visualize_crop_regions(args.image, save_path=save_path)
    
    elif args.weights_only:
        print("生成融合权重可视化...")
        save_path = output_dir / f"{image_name}_weights.png"
        generator.visualize_fusion_weights(args.image, save_path=save_path)
    
    else:
        # 生成所有可视化
        print("生成综合可视化...")
        generator.generate_comprehensive_visualization(
            args.image,
            class_names=class_names,
            output_dir=args.output
        )
    
    print(f"\n✓ 完成！所有结果已保存至: {args.output}")


if __name__ == '__main__':
    main()
