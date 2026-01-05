import os
import pandas as pd
import shutil

# 创建文件夹
dataset_dir = 'dataset'
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

# 读取train_labels.csv文件
df = pd.read_csv('train_labels.csv')

# 编写label_map.txt文件
label_map_path = 'label_map.txt'
with open(label_map_path, 'w', encoding='utf-8') as f:
    f.write('category_id,chinese_name,english_name\n')
    # 写入每个类别的映射关系
    unique_categories = df[['category_id', 'chinese_name', 'english_name']].drop_duplicates()
    for index, row in unique_categories.iterrows():
        f.write(f"{row['category_id']},{row['chinese_name']},{row['english_name']}\n")

# 遍历train_labels.csv文件的每一行
for index, row in df.iterrows():
    filename = row['filename']
    category_id = str(row['category_id'])

    # 创建类别文件夹
    category_dir = os.path.join(dataset_dir, category_id)
    if not os.path.exists(category_dir):
        os.makedirs(category_dir)

    # 将文件移动到对应类别文件夹
    source_path = os.path.join('train', filename)
    destination_path = os.path.join(category_dir, filename)
    if os.path.exists(source_path):
        shutil.move(source_path, destination_path)

print("Dataset created successfully with category_id as folder names!")
print(f"Label map created at: {label_map_path}")