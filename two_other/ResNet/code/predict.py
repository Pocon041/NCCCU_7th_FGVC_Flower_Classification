import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import pandas as pd
import json
import sys

def load_model(model_path='../model/best_model.pth', config_path='../model/config.json'):
    """加载模型和配置"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = models.resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, config['num_classes'])
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, config, device

def predict_image(image_path, top_k=5):
    """预测单张图片"""
    model, config, device = load_model()
    
    # 预处理
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        topk_probs, topk_indices = torch.topk(probabilities, top_k)
        
        results = []
        for i in range(top_k):
            internal_id = topk_indices[i].item()
            confidence = topk_probs[i].item()
            
            if str(internal_id) in config['class_mapping']:
                class_info = config['class_mapping'][str(internal_id)]
                results.append({
                    'rank': i+1,
                    'class_id': class_info['original_id'],
                    'chinese_name': class_info['chinese_name'],
                    'english_name': class_info['english_name'],
                    'confidence': confidence
                })
        
        return results

def batch_predict(test_dir, output_path):
    """批量预测"""
    model, config, device = load_model()
    results = []
    image_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg','.bmp', '.gif', '.webp'))]
    
    for image_file in image_files:
        image_path = os.path.join(test_dir, image_file)
        prediction = predict_image(image_path, top_k=1)[0]  # 取最高置信度的结果
        
        results.append({
            'filename': image_file,
            'predicted_class': prediction['class_id'],
            'confidence': prediction['confidence']
        })
    
    # 保存结果
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"预测结果已保存到: {output_path}")
    return df

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python predict.py <测试集文件夹> <输出路径>")
        sys.exit(1)

    test_dir = sys.argv[1]
    output_path = sys.argv[2]

    batch_predict(test_dir, output_path)
