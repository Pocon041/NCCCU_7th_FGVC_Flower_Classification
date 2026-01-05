"""
DINOv3-AFM 独立预测脚本
使用导出的 TorchScript 模型进行推理，不依赖 timm 库

用法: python predict_standalone.py '测试集文件夹' 'results/submission.csv'
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import pandas as pd
import sys
import json
from concurrent.futures import ThreadPoolExecutor
import threading


def load_standalone_model(model_path='../model/AFM_standalone_9750_traced.pt', 
                          config_path='../model/config.json'):
    """
    加载独立的 TorchScript 模型
    
    Args:
        model_path: TorchScript 模型文件路径
        config_path: 配置文件路径 (JSON 格式，包含类别映射)
    
    Returns:
        model: 加载的 TorchScript 模型
        config: 配置信息
        device: 设备
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"正在加载独立模型: {model_path}")
    
    try:
        # 加载 TorchScript 模型
        model = torch.jit.load(model_path, map_location=device)
        model.eval()
        print("  TorchScript 模型加载成功")
    except Exception as e:
        print(f"  加载模型失败: {e}")
        raise
    
    # 加载配置文件
    config = {}
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        print(f"  配置文件加载成功 (类别数: {config.get('num_classes', 'unknown')})")
    else:
        print(f"  警告: 配置文件不存在: {config_path}")
    
    return model, config, device


class TestTimeAugmentation:
    """测试时增强（TTA）"""
    def __init__(self, use_hflip=True, use_vflip=True, use_rotate=False):
        self.use_hflip = use_hflip
        self.use_vflip = use_vflip
        self.use_rotate = use_rotate
        
        self.num_augments = 1
        if use_hflip:
            self.num_augments += 1
        if use_vflip:
            self.num_augments += 1
        if use_rotate:
            self.num_augments += 3
    
    def __call__(self, model, images):
        batch_logits = []
        
        # 1. 原始图像
        outputs = model(images)
        if isinstance(outputs, tuple):
            final_logits = outputs[0]
        else:
            final_logits = outputs
        batch_logits.append(final_logits)
        
        # 2. 水平翻转
        if self.use_hflip:
            flipped = torch.flip(images, dims=[3])
            outputs = model(flipped)
            if isinstance(outputs, tuple):
                final_logits = outputs[0]
            else:
                final_logits = outputs
            batch_logits.append(final_logits)
        
        # 3. 垂直翻转
        if self.use_vflip:
            flipped = torch.flip(images, dims=[2])
            outputs = model(flipped)
            if isinstance(outputs, tuple):
                final_logits = outputs[0]
            else:
                final_logits = outputs
            batch_logits.append(final_logits)
        
        # 4. 旋转
        if self.use_rotate:
            for k in [1, 2, 3]:
                rotated = torch.rot90(images, k=k, dims=[2, 3])
                outputs = model(rotated)
                if isinstance(outputs, tuple):
                    final_logits = outputs[0]
                else:
                    final_logits = outputs
                batch_logits.append(final_logits)
        
        avg_logits = torch.stack(batch_logits).mean(dim=0)
        return avg_logits


def batch_predict(test_dir, output_path, model_path='../model/AFM_standalone_traced.pt',
                  config_path='../model/config.json', use_tta=True, img_size=448,
                  batch_size=64, use_fp16=False, num_workers=8):
    """
    批量预测 (优化版: 批量推理 + 多线程预加载)
    
    Args:
        test_dir: 测试图片文件夹
        output_path: 输出 CSV 文件路径
        model_path: TorchScript 模型路径
        config_path: 配置文件路径
        use_tta: 是否使用 TTA
        img_size: 输入图像尺寸
        batch_size: 批量大小
        use_fp16: 是否使用半精度
        num_workers: 图片预加载线程数
    """
    model, config, device = load_standalone_model(model_path, config_path)
    
    # CUDA 预热
    if device.type == 'cuda':
        dummy = torch.randn(1, 3, img_size, img_size, device=device)
        with torch.no_grad():
            _ = model(dummy)
        torch.cuda.synchronize()
        print("  CUDA 预热完成")
    
    # 创建 TTA 增强器
    if use_tta:
        tta_augmenter = TestTimeAugmentation(
            use_hflip=True,
            use_vflip=True,
            use_rotate=False
        )
        print(f"  TTA 已启用 (增强数: {tta_augmenter.num_augments}x)")
    else:
        tta_augmenter = None
        print("  TTA 未启用")
    
    # 预处理
    resize_size = int(img_size * 1.143)
    transform = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.get('mean', [0.485, 0.456, 0.406]),
            std=config.get('std', [0.229, 0.224, 0.225])
        )
    ])
    
    results = []
    image_files = [f for f in os.listdir(test_dir) 
                   if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.gif', '.webp'))]
    
    print(f"开始预测 {len(image_files)} 张图片 (batch={batch_size}, workers={num_workers})...")
    
    import time
    start_time = time.time()
    
    # 多线程图片加载函数
    def load_image(image_file):
        image_path = os.path.join(test_dir, image_file)
        try:
            image = Image.open(image_path).convert('RGB')
            tensor = transform(image)
            return (image_file, tensor, None)
        except Exception as e:
            return (image_file, None, str(e))
    
    # 批量推理
    num_batches = (len(image_files) + batch_size - 1) // batch_size
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for batch_idx in range(num_batches):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, len(image_files))
            batch_files = image_files[batch_start:batch_end]
            
            # 多线程加载图片
            futures = list(executor.map(load_image, batch_files))
            
            batch_tensors = []
            valid_files = []
            
            for image_file, tensor, error in futures:
                if tensor is not None:
                    batch_tensors.append(tensor)
                    valid_files.append(image_file)
                elif error:
                    print(f"处理图片 {image_file} 时出错: {error}")
            
            if len(batch_tensors) == 0:
                continue
            
            # 堆叠成批量张量并传输到 GPU
            batch_tensor = torch.stack(batch_tensors).to(device, non_blocking=True)
            
            with torch.no_grad():
                if use_tta and tta_augmenter is not None:
                    outputs = tta_augmenter(model, batch_tensor)
                else:
                    outputs = model(batch_tensor)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]
                
                probabilities = F.softmax(outputs, dim=1)
                confidences, predicted_classes = torch.max(probabilities, dim=1)
                
                # 处理每个预测结果
                for i, image_file in enumerate(valid_files):
                    internal_id = predicted_classes[i].item()
                    
                    # 映射回原始类别 ID
                    if 'class_mapping' in config and str(internal_id) in config['class_mapping']:
                        class_info = config['class_mapping'][str(internal_id)]
                        original_id = class_info['original_id']
                    else:
                        original_id = internal_id
                    
                    results.append({
                        'filename': image_file,
                        'category_id': original_id,
                        'confidence': confidences[i].item()
                    })
            
            if (batch_idx + 1) % 5 == 0 or batch_idx == num_batches - 1:
                print(f"已完成: {min(batch_end, len(image_files))}/{len(image_files)}")
    
    # 保存结果
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    
    # 统计时间
    total_time = time.time() - start_time
    avg_time = total_time / len(results) if len(results) > 0 else 0
    
    print(f"\n总共处理了 {len(results)} 张图片")
    print(f"总耗时: {total_time:.2f} 秒")
    print(f"平均每张: {avg_time*1000:.2f} 毫秒")
    print(f"处理速度: {len(results)/total_time:.2f} 张/秒")
    if len(results) > 0:
        print(f"平均置信度: {df['confidence'].mean():.4f}")
    print(f"预测完成! 结果已保存到: {output_path}")
    
    return df


if __name__ == '__main__':
    # 默认参数
    test_dir = sys.argv[1] if len(sys.argv) > 1 else '../test'
    output_path = sys.argv[2] if len(sys.argv) > 2 else '../results/submission.csv'
    
    # 优化参数
    use_tta = False
    model_path = '../model/AFM_standalone_9750_traced.pt'
    config_path = '../model/config.json'
    img_size = 448
    batch_size = 128     # 批量大小 (增大以提升吞吐量)
    num_workers = 16     # 图片加载线程数
    use_fp16 = False    # TorchScript 不支持 FP16
    
    # 解析额外参数
    for arg in sys.argv[3:]:
        if arg == '--tta':
            use_tta = True
        elif arg.startswith('--model='):
            model_path = arg.split('=')[1]
        elif arg.startswith('--config='):
            config_path = arg.split('=')[1]
        elif arg.startswith('--img-size='):
            img_size = int(arg.split('=')[1])
        elif arg.startswith('--batch='):
            batch_size = int(arg.split('=')[1])
        elif arg.startswith('--workers='):
            num_workers = int(arg.split('=')[1])
    
    print("="*60)
    print(f"测试集路径: {test_dir}")
    print(f"输出路径: {output_path}")
    print(f"模型路径: {model_path}")
    print(f"输入尺寸: {img_size}x{img_size}")
    print(f"批量大小: {batch_size}")
    print(f"加载线程: {num_workers}")
    print(f"TTA: {'启用' if use_tta else '禁用'}")
    print("="*60)
    
    if not os.path.exists(model_path):
        print(f"\n错误: 找不到模型文件 {model_path}")
        print("请先运行 export_standalone_model.py 导出模型!")
    else:
        batch_predict(test_dir, output_path, model_path, config_path, 
                     use_tta, img_size, batch_size, use_fp16, num_workers)
