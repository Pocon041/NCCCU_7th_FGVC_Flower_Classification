# 如果 DINOv2 224 不工作，使用这个版本
# 只需修改模型加载部分

# 替换为 ConvNeXt V2（2023年，性能接近 DINOv2）
try:
    print("正在下载 ConvNeXt V2-Base 预训练模型...")
    base_model = timm.create_model(
        'convnextv2_base.fcmae_ft_in22k_in1k',  # ConvNeXt V2
        pretrained=True, 
        features_only=True
    )
    print("✓ ConvNeXt V2 模型加载成功 (224×224 原生支持)")
except Exception as e:
    print(f"⚠ 预训练模型下载失败: {e}")
    base_model = timm.create_model(
        'convnextv2_base.fcmae_ft_in22k_in1k',
        pretrained=False, 
        features_only=True
    )

# 修改 FPN 特征维度（ConvNeXt V2 和 V1 相同）
# self.stage_dims = [256, 512, 1024]  # 在 FeaturePyramidClassifier 中
