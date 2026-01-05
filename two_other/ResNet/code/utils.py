import os
import pandas as pd
import shutil
from torchvision import transforms
from PIL import Image

def organize_dataset(csv_path, train_dir, output_dir='flower_classification'):
    """整理数据集"""
    df = pd.read_csv(csv_path)
    os.makedirs(output_dir, exist_ok=True)
    
    copied_count = 0
    for _, row in df.iterrows():
        filename = row['filename']
        category_id = str(row['category_id'])
        
        src_path = os.path.join(train_dir, filename)
        dest_dir = os.path.join(output_dir, category_id)
        dest_path = os.path.join(dest_dir, filename)
        
        os.makedirs(dest_dir, exist_ok=True)
        
        if os.path.exists(src_path):
            shutil.copy2(src_path, dest_path)
            copied_count += 1
    
    # 保存类别映射
    mapping_df = df[['category_id', 'chinese_name', 'english_name']].drop_duplicates()
    mapping_df.to_csv(os.path.join(output_dir, 'class_mapping.csv'), index=False)
    
    print(f"数据集整理完成！复制了 {copied_count} 张图片")
    return output_dir

def create_model_config(data_dir, output_path='../model/config.json'):
    """创建模型配置文件"""
    import json
    
    # 读取类别映射
    mapping_file = os.path.join(data_dir, 'class_mapping.csv')
    df = pd.read_csv(mapping_file)
    
    # 获取文件夹顺序
    folders = sorted([f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))])
    
    class_mapping = {}
    for internal_id, folder_name in enumerate(folders):
        original_id = int(folder_name)
        matching_rows = df[df['category_id'] == original_id]
        if not matching_rows.empty:
            row = matching_rows.iloc[0]
            class_mapping[str(internal_id)] = {
                'original_id': original_id,
                'chinese_name': row['chinese_name'],
                'english_name': row['english_name']
            }
    
    config = {
        'num_classes': len(folders),
        'class_mapping': class_mapping,
        'input_size': 224,
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225]
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    print(f"配置文件已保存: {output_path}")
    return config