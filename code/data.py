"""
数据相关：
  - CSVImageDataset: CSV-based 图像数据集（可选内存缓存）
"""
import io
import os
import random
import warnings

import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFile, ImageFilter, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

class RandomRotate90:
    def __init__(self, p=0.0):
        self.p = p

    def __call__(self, img):
        if self.p <= 0 or random.random() >= self.p:
            return img
        k = random.randint(1, 3)
        if k == 1:
            return img.transpose(Image.Transpose.ROTATE_90)
        if k == 2:
            return img.transpose(Image.Transpose.ROTATE_180)
        return img.transpose(Image.Transpose.ROTATE_270)


class FlowerPreservingRandomResizedCrop:
    def __init__(self, size, scale=(0.7, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0),
                 center_jitter=0.25):
        self.size = size
        self.scale = scale
        self.ratio = ratio
        self.center_jitter = center_jitter
        self.interpolation = transforms.InterpolationMode.BICUBIC

    def __call__(self, img):
        width, height = img.size
        area = height * width
        log_ratio = torch.log(torch.tensor(self.ratio))

        for _ in range(10):
            target_area = area * random.uniform(self.scale[0], self.scale[1])
            aspect_ratio = torch.exp(torch.empty(1).uniform_(log_ratio[0], log_ratio[1])).item()

            crop_w = int(round((target_area * aspect_ratio) ** 0.5))
            crop_h = int(round((target_area / aspect_ratio) ** 0.5))
            if 0 < crop_w <= width and 0 < crop_h <= height:
                max_dx = max(width - crop_w, 0)
                max_dy = max(height - crop_h, 0)
                cx = width * 0.5 + random.uniform(-self.center_jitter, self.center_jitter) * max_dx
                cy = height * 0.5 + random.uniform(-self.center_jitter, self.center_jitter) * max_dy
                left = int(round(cx - crop_w * 0.5))
                top = int(round(cy - crop_h * 0.5))
                left = min(max(left, 0), max_dx)
                top = min(max(top, 0), max_dy)
                return TF.resized_crop(
                    img, top, left, crop_h, crop_w,
                    [self.size, self.size],
                    interpolation=self.interpolation,
                )

        side = min(width, height)
        return TF.resize(TF.center_crop(img, [side, side]), [self.size, self.size],
                         interpolation=self.interpolation)


class RandomFlowerBackgroundAug:
    def __init__(self, p=0.0, blur_radius=(1.0, 4.0), desat_strength=0.75,
                 darken_factor=(0.75, 0.95), fg_scale=0.78):
        self.p = p
        self.blur_radius = blur_radius
        self.desat_strength = desat_strength
        self.darken_factor = darken_factor
        self.fg_scale = fg_scale

    def __call__(self, img):
        if self.p <= 0 or random.random() >= self.p:
            return img
        width, height = img.size
        mask = Image.new('L', img.size, 0)
        draw = ImageDraw.Draw(mask)
        rx = width * self.fg_scale * 0.5
        ry = height * self.fg_scale * 0.5
        cx = width * 0.5
        cy = height * 0.5
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(radius=max(3, int(min(width, height) * 0.025))))

        bg = img.copy()
        mode = random.choice(('blur', 'desat', 'darken', 'blur_desat', 'blur_darken'))
        if 'blur' in mode:
            bg = bg.filter(ImageFilter.GaussianBlur(radius=random.uniform(*self.blur_radius)))
        if 'desat' in mode:
            gray = ImageOps.grayscale(bg).convert('RGB')
            bg = Image.blend(bg, gray, self.desat_strength)
        if 'darken' in mode:
            bg = ImageEnhance.Brightness(bg).enhance(random.uniform(*self.darken_factor))
        return Image.composite(img, bg, mask)


# ===========================================================================
# Dataset
# ===========================================================================
class CSVImageDataset(Dataset):
    """
    从 CSV (filename, category_id) 加载图像。
    cache_in_memory=True 时把所有图片**字节流**缓存到内存（不预解码），
    每次 __getitem__ 仍走 PIL decode → RandomResizedCrop 等增强不受限。
    """
    def __init__(self, csv_file, img_dir, transform=None, cache_in_memory=False):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

        sorted_labels = sorted(self.data['category_id'].unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(sorted_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.classes = [str(label) for label in sorted_labels]
        self.class_to_idx = self.label_to_idx

        self.cache = None
        if cache_in_memory:
            self._build_cache()

    def _build_cache(self):
        print(f"正在缓存 {len(self.data)} 张图片到内存...")
        self.cache = [None] * len(self.data)
        total_bytes = 0
        for i in tqdm(range(len(self.data)), desc='缓存中'):
            fname = os.path.join(self.img_dir, self.data.iloc[i]['filename'])
            with open(fname, 'rb') as f:
                buf = f.read()
            self.cache[i] = buf
            total_bytes += len(buf)
        print(f"  缓存完成: {total_bytes / (1024 ** 3):.2f} GB ({len(self.data)} 张)")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 注意：不做 retry 跨 idx 跳转，避免 val 阶段误读 train 样本（数据泄露）
        try:
            label = self.data.iloc[idx]['category_id']
            label_idx = self.label_to_idx[label]
            if self.cache is not None:
                image = Image.open(io.BytesIO(self.cache[idx])).convert('RGB')
            else:
                img_name = os.path.join(self.img_dir, self.data.iloc[idx]['filename'])
                image = Image.open(img_name).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label_idx
        except (OSError, IOError) as e:
            warnings.warn(f"图像加载失败: {self.data.iloc[idx]['filename']}, 错误: {e}")
            raise

