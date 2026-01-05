import torch
import pandas as pd
from PIL import Image, ImageFile
from torch.utils.data import Dataset, WeightedRandomSampler
import os
import numpy as np
import warnings

ImageFile.LOAD_TRUNCATED_IMAGES = True

class CSVImageDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        
        self.label_to_idx = {label: idx for idx, label in enumerate(sorted(self.data['category_id'].unique()))}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        
        self.classes = [str(label) for label in sorted(self.data['category_id'].unique())]
        self.class_to_idx = self.label_to_idx
        
        self._compute_class_stats()
    
    def _compute_class_stats(self):
        self.class_counts = {}
        for label in self.label_to_idx.keys():
            count = len(self.data[self.data['category_id'] == label])
            idx = self.label_to_idx[label]
            self.class_counts[idx] = count
        
        print(f"\n数据集统计信息:")
        print(f"  - 总样本数: {len(self.data)}")
        print(f"  - 类别数量: {len(self.classes)}")
        print(f"  - 最大类别样本数: {max(self.class_counts.values())}")
        print(f"  - 最小类别样本数: {min(self.class_counts.values())}")
        print(f"  - 平均类别样本数: {np.mean(list(self.class_counts.values())):.1f}")
        
        small_sample_classes = [idx for idx, count in self.class_counts.items() if count < 50]
        if small_sample_classes:
            print(f"  - 小样本类别(<50): {len(small_sample_classes)}个")
    
    def get_sample_weights(self, mode='balanced'):
        if mode == 'balanced':
            class_weights = {idx: 1.0 / count for idx, count in self.class_counts.items()}
        elif mode == 'sqrt':
            class_weights = {idx: 1.0 / np.sqrt(count) for idx, count in self.class_counts.items()}
        else:
            class_weights = {idx: 1.0 for idx in self.class_counts.keys()}
        
        sample_weights = []
        for i in range(len(self.data)):
            label = self.data.iloc[i]['category_id']
            label_idx = self.label_to_idx[label]
            sample_weights.append(class_weights[label_idx])
        
        return torch.DoubleTensor(sample_weights)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        max_retries = 3
        for attempt in range(max_retries):
            try:
                img_name = os.path.join(self.img_dir, self.data.iloc[idx]['filename'])
                image = Image.open(img_name)
                image = image.convert('RGB')
                label = self.data.iloc[idx]['category_id']
                label_idx = self.label_to_idx[label]
                
                if self.transform:
                    image = self.transform(image)
                
                return image, label_idx
            except (OSError, IOError) as e:
                if attempt < max_retries - 1:
                    idx = (idx + 1) % len(self.data)
                    continue
                else:
                    warnings.warn(f"图像加载失败: {self.data.iloc[idx]['filename']}, 错误: {e}")
                    raise
