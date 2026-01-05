import torch
import pandas as pd
from PIL import Image, ImageFile
from torch.utils.data import Dataset
import os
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
        self.num_classes = len(self.label_to_idx)
    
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


class SubsetWrapper(Dataset):
    """为 Subset 添加自定义 transform"""
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
    
    def __getitem__(self, idx):
        image, label = self.subset[idx]
        if self.transform:
            image = self.transform(image)
        return image, label
    
    def __len__(self):
        return len(self.subset)
