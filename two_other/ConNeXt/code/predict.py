
import os
import sys
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# 从本地模块导入
from model import create_model

# 预测数据集
class TestDataset(Dataset):
    def __init__(self, test_dir, transform=None):
        self.test_dir = test_dir
        self.image_files = [f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.test_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, self.image_files[idx]

# 预测函数
def predict(model, test_loader, device):
    model.eval()
    predictions = []
    probabilities = []
    filenames = []
    with torch.no_grad():
        for images, fns in tqdm(test_loader, desc="预测"):
            images = images.to(device)
            outputs = model(images)
            # 计算概率
            probs = torch.nn.functional.softmax(outputs, dim=1)
            max_probs, predicted_indices = torch.max(probs, 1)
            
            predictions.extend(predicted_indices.cpu().numpy())
            probabilities.extend(max_probs.cpu().numpy())
            filenames.extend(fns)
    return filenames, predictions, probabilities

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("用法: python predict.py <测试集文件夹> <输出文件路径>")
        sys.exit(1)

    test_dir = sys.argv[1]
    output_csv = sys.argv[2]
    model_path = '../model/best_model.pth'  # 指向最佳模型

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 使用硬编码的类别ID列表创建映射
    category_ids = [164, 165, 166, 167, 169, 171, 172, 173, 1734, 174, 1743, 1747, 1749, 1750, 1751, 1759, 176, 1765, 177, 1770, 1772, 1774, 1776, 1777, 178, 1780, 1784, 1785, 1786, 1789, 179, 1796, 1797, 180, 1801, 1805, 1806, 1808, 1818, 1827, 183, 1833, 184, 185, 186, 188, 189, 190, 192, 193, 194, 195, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245]
    unique_ids = sorted(category_ids)
    id_to_idx = {id: idx for idx, id in enumerate(unique_ids)}
    idx_to_id = {v: k for k, v in id_to_idx.items()}
    num_classes = len(id_to_idx)

    # 加载模型
    if not os.path.exists(model_path):
        print(f"错误: 模型文件未找到 at '{model_path}'")
        sys.exit(1)
    model = create_model(num_classes, pretrained=False) # 在预测时不加载预训练权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)

    # 定义测试集转换
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 创建测试数据加载器
    test_dataset = TestDataset(test_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=min(os.cpu_count(), 4))

    # 执行预测
    filenames, preds_indices, probs = predict(model, test_loader, device)

    # 将预测索引转换回类别ID
    predicted_category_ids = [idx_to_id[i] for i in preds_indices]

    # 创建并保存提交文件
    submission_df = pd.DataFrame({
        'filename': filenames,
        'category_id': predicted_category_ids,
        'probability': probs
    })
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    submission_df.to_csv(output_csv, index=False)

    print(f"预测完成！结果已保存到 {output_csv}")
