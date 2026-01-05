import os
import shutil
import pandas as pd

csv_path = r'd:\Final\6\results\dataset_eval.csv'
output_path = r'd:\Final\6\results\dataset_eval_errors_from_csv.csv'

# 读取预测结果
df = pd.read_csv(csv_path)

# 只保留预测错误的样本
errors_df = df[df['correct'] == 0]

# 保存到新的 CSV
errors_df.to_csv(output_path, index=False, encoding='utf-8-sig')

print(f'总样本数: {len(df)}')
print(f'预测错误样本数: {len(errors_df)}')
print(f'错误样本已保存到: {output_path}')
print('前几行预览:')
print(errors_df.head())

dataset_root = r'd:\Final\6\dataset'
error_img_root = r'd:\Final\6\results\error_images'

copied = 0
missing = 0

for _, row in errors_df.iterrows():
    folder_id = str(row['folder_id'])
    filename = row['filename']

    src = os.path.join(dataset_root, folder_id, filename)
    dst_dir = os.path.join(error_img_root, folder_id)
    dst = os.path.join(dst_dir, filename)

    if not os.path.exists(src):
        print(f'找不到源文件: {src}')
        missing += 1
        continue

    os.makedirs(dst_dir, exist_ok=True)
    shutil.copy2(src, dst)
    copied += 1

print(f'已成功拷贝错误图片: {copied} 张')
print(f'缺失图片: {missing} 张')