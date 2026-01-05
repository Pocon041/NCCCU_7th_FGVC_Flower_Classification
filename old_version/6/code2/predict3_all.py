""" 
DINOv3-AFM 独立预测脚本
使用训练好的 best_model.pth 进行推理

架构: DINOv3-AFM (自适应融合模型)
  - 全局分支: 处理原始图像，提供上下文语义
  - 局部分支 1/2: 注意力引导的区域裁剪，捕获高分辨率细节
  - 自适应权重: 可学习的 Logits 融合权重
  - CBAM(ELA): 极值局部通道注意力
  - CBP: 每个分支独立的二阶特征交互
支持: TTA 测试时增强

用法: python predict.py '测试集文件夹' 'results/submission.csv'
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import pandas as pd
import sys
import json

# 导入自定义模块
from model import MaxViTWithFPN, TestTimeAugmentation

def load_model(model_path='../model/best_model_9805.pth', config_path='../model/config.json'):
    """
    加载模型和配置
    Args:
    model_path: 模型文件路径
    config_path: 配置文件路径
    Returns:
    model: 加载的模型
    config: 配置信息
    device: 设备
    """
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"正在加载模型: {model_path}")
    try:
        # 先尝试直接加载文件
        loaded = torch.load(model_path, map_location=device, weights_only=False)
        
        if isinstance(loaded, torch.jit.ScriptModule):
            # 如果是 TorchScript，直接使用
            print("✓ 检测到 TorchScript 模型")
            model = loaded
        else:
            # 如果是 state_dict，创建模型结构并加载
            print("✓ 检测到 state_dict，创建模型结构")
            from model import MaxViTWithFPN
            import timm
            
            base_model = timm.create_model(
                'timm/vit_base_patch16_dinov3.lvd1689m', 
                pretrained=False, 
                features_only=True,
                img_size=448
            )
            # 创建 DINOv3-AFM 模型
            model = MaxViTWithFPN(
                base_model, 
                config['num_classes'], 
                fusion_dim=768, 
                use_timm=True,
                stage_dims=[768, 768, 768],  # 显式指定 DINOv3 特征维度，与 train.py 一致
                num_parts=2,
                img_size=448,
                use_mval=True
            )
            model.load_state_dict(loaded)
        
        model.to(device)
        model.eval()
        print("✓ 模型加载成功")
        
    except Exception as e:
        print(f"✗ 加载模型失败: {e}")
        raise
    
    return model, config, device

def batch_predict(test_dir, output_path, use_tta=True):
    """简单批量预测（扁平文件夹），保留以备后用"""
    model, config, device = load_model()
    
    # 创建 TTA 增强器
    if use_tta:
        tta_augmenter = TestTimeAugmentation(
            use_hflip=True,   # 水平翻转
            use_vflip=True,   # 垂直翻转
            use_rotate=False  # 旋转增强 (train.py 中为 False)
        )
        print(f"✓ TTA 已启用 (增强数: {tta_augmenter.num_augments}x)")
    else:
        tta_augmenter = None
        print("✓ TTA 未启用")
    
    # 预处理
    transform = transforms.Compose([
        transforms.Resize(512),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.get('mean', [0.485, 0.456, 0.406]),
            std=config.get('std', [0.229, 0.224, 0.225])
        )
    ])
    
    results = []
    image_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.gif', '.webp'))]
    
    print(f"在文件夹 {test_dir} 中找到的文件:")
    for f in os.listdir(test_dir):
        print(f"  {f}")
    print(f"过滤后的图片文件: {image_files}")

    print(f"开始预测 {len(image_files)} 张图片...")
    
    for idx, image_file in enumerate(image_files, 1):
        print(f"处理图片: {image_file}")
        image_path = os.path.join(test_dir, image_file)
        
        try:
            # 加载图片
            image = Image.open(image_path).convert('RGB')
            image_tensor = transform(image).unsqueeze(0).to(device)
            
            # 预测
            with torch.no_grad():
                if use_tta and tta_augmenter is not None:
                    # TTA 返回单个 final_logits
                    outputs = tta_augmenter(model, image_tensor)
                else:
                    # 模型返回 4 个 logits，只使用 final_logits
                    outputs, _, _, _ = model(image_tensor)
                
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                confidence, predicted_class = torch.max(probabilities, 0)
                
                internal_id = predicted_class.item()
                if str(internal_id) in config['class_mapping']:
                    class_info = config['class_mapping'][str(internal_id)]
                    results.append({
                        'filename': image_file,
                        'category_id': class_info['original_id'],
                        'confidence': confidence.item()
                    })
                else:
                    # 如果类别ID不在映射中，使用内部ID
                    results.append({
                        'filename': image_file,
                        'category_id': internal_id,
                        'confidence': confidence.item()
                    })
            
        except Exception as e:
            print(f"处理图片 {image_file} 时出错: {e}")
            continue
        
        # 显示进度
        if idx % 100 == 0:
            print(f"已完成: {idx}/{len(image_files)}")
    
    # 保存结果
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"总共处理了 {len(results)} 张图片")
    print("结果预览:", results[:3])  # 显示前3个结果
    print(f"✓ 预测完成！结果已保存到: {output_path}")
    if len(results) > 0:
        print(f"✓ 平均置信度: {df['confidence'].mean():.4f}")
    return df


def evaluate_dataset(dataset_root, output_path, use_tta=True):
    """在完整数据集上评估模型，统计每个类别的正确率"""
    model, config, device = load_model()

    # 创建 TTA 增强器
    if use_tta:
        tta_augmenter = TestTimeAugmentation(
            use_hflip=True,
            use_vflip=True,
            use_rotate=False
        )
        print(f"✓ TTA 已启用 (增强数: {tta_augmenter.num_augments}x)")
    else:
        tta_augmenter = None
        print("✓ TTA 未启用")

    # 预处理，与训练/可视化保持一致
    transform = transforms.Compose([
        transforms.Resize(512),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.get('mean', [0.485, 0.456, 0.406]),
            std=config.get('std', [0.229, 0.224, 0.225])
        )
    ])

    class_mapping = config.get('class_mapping', {})

    # original_id -> 中文名
    original_to_name = {}
    for internal_id_str, info in class_mapping.items():
        try:
            orig_id = int(info['original_id'])
        except Exception:
            continue
        original_to_name[orig_id] = info.get('chinese_name', f'Class_{orig_id}')

    # 统计每个类别的正确/总数
    per_class_stats = {}  # orig_id -> {"correct": int, "total": int}
    results = []

    # 列出所有类别子文件夹
    class_dirs = sorted([
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d))
    ])

    total_images = 0

    for class_dir in class_dirs:
        class_path = os.path.join(dataset_root, class_dir)
        try:
            gt_original_id = int(class_dir)
        except ValueError:
            print(f"跳过非数字类别文件夹: {class_dir}")
            continue

        image_files = [
            f for f in os.listdir(class_path)
            if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.gif', '.webp'))
        ]
        if not image_files:
            continue

        per_class_stats.setdefault(gt_original_id, {"correct": 0, "total": 0})
        class_name = original_to_name.get(gt_original_id, "")

        print(f"\n===== 评估类别 {gt_original_id} ({class_name})，共 {len(image_files)} 张图像 =====")

        for idx, image_file in enumerate(image_files, 1):
            image_path = os.path.join(class_path, image_file)
            try:
                image = Image.open(image_path).convert('RGB')
            except Exception as e:
                print(f"  打开图片失败 {image_path}: {e}")
                continue

            image_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                if use_tta and tta_augmenter is not None:
                    outputs = tta_augmenter(model, image_tensor)
                else:
                    outputs, _, _, _ = model(image_tensor)

                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                confidence, predicted_class = torch.max(probabilities, 0)
                internal_id = predicted_class.item()

                if str(internal_id) in class_mapping:
                    info = class_mapping[str(internal_id)]
                    pred_original_id = int(info['original_id'])
                    pred_name = info.get('chinese_name', f'Class_{pred_original_id}')
                else:
                    pred_original_id = internal_id
                    pred_name = f'Class_{internal_id}'

            correct = int(pred_original_id == gt_original_id)
            per_class_stats[gt_original_id]['total'] += 1
            per_class_stats[gt_original_id]['correct'] += correct
            total_images += 1

            results.append({
                'folder_id': gt_original_id,
                'filename': image_file,
                'gt_original_id': gt_original_id,
                'gt_name': class_name,
                'pred_original_id': pred_original_id,
                'pred_name': pred_name,
                'correct': correct,
                'confidence': confidence.item()
            })

            if idx % 50 == 0:
                print(f"  已处理 {idx}/{len(image_files)} 张")

    # 统计结果
    print("\n========== 按类别统计结果 ==========")
    per_class_rows = []
    total_correct = 0
    for orig_id in sorted(per_class_stats.keys()):
        stat = per_class_stats[orig_id]
        total = stat['total']
        correct = stat['correct']
        acc = correct / total if total > 0 else 0.0
        name = original_to_name.get(orig_id, "")
        total_correct += correct
        print(f"类别 {orig_id:3d} ({name}): acc={acc:.4f} ({correct}/{total})")
        per_class_rows.append({
            'original_id': orig_id,
            'name': name,
            'total': total,
            'correct': correct,
            'accuracy': acc
        })

    overall_acc = total_correct / total_images if total_images > 0 else 0.0
    print(f"\n整体准确率: {overall_acc:.4f} ({total_correct}/{total_images})")

    if per_class_rows:
        macro_acc = sum(r['accuracy'] for r in per_class_rows) / len(per_class_rows)
        print(f"平均每类准确率: {macro_acc:.4f}")

    # 保存明细和每类统计
    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        df_pred = pd.DataFrame(results)
        df_pred.to_csv(output_path, index=False)
        print(f"\n✓ 详细预测结果已保存到: {output_path}")

        # 额外导出预测错误的样本列表
        errors_df = df_pred[df_pred['correct'] == 0]
        errors_path = os.path.splitext(output_path)[0] + '_errors.csv'
        errors_df.to_csv(errors_path, index=False)
        print(f"✗ 预测错误样本已保存到: {errors_path} (共 {len(errors_df)} 张)")

        metrics_path = os.path.splitext(output_path)[0] + '_per_class.csv'
        df_metrics = pd.DataFrame(per_class_rows)
        df_metrics.to_csv(metrics_path, index=False)
        print(f"✓ 每类统计结果已保存到: {metrics_path}")

    return per_class_stats


if __name__ == '__main__':
    # 命令行参数: 数据集根目录 [输出CSV路径] [--no-tta]
    if len(sys.argv) < 2:
        print("用法: python predict3_all.py <dataset_root> [output_csv_path] [--no-tta]")
        sys.exit(1)

    dataset_root = sys.argv[1]

    # 第二个参数如果存在且不是 --no-tta，则视为输出路径
    if len(sys.argv) >= 3 and not sys.argv[2].startswith('--'):
        output_path = sys.argv[2]
        arg_offset = 3
    else:
        # 默认输出到上级 results 目录
        output_path = '../results/dataset_eval.csv'
        arg_offset = 2

    # 检查是否禁用 TTA
    use_tta = True
    if len(sys.argv) > arg_offset and sys.argv[arg_offset] == '--no-tta':
        use_tta = False

    print("="*60)
    print("DINOv3-AFM 全数据集评估脚本")
    print("自适应融合模型 (Adaptive Fusion Model)")
    print("="*60)
    print(f"数据集根目录: {dataset_root}")
    print(f"输出预测CSV: {output_path}")
    print(f"TTA 状态: {'启用' if use_tta else '禁用'}")
    print("="*60)

    evaluate_dataset(dataset_root, output_path, use_tta=use_tta)