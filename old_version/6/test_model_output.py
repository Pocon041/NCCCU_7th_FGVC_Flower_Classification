"""快速测试模型输出是否正常"""
import torch
import torch.nn.functional as F

# 加载模型
model_path = 'model/best_model_9793.pt'
model = torch.jit.load(model_path)
model.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# 创建随机输入
test_input = torch.randn(1, 3, 448, 448).to(device)

# 推理
with torch.no_grad():
    final_logits, logits_g, logits_l1, logits_l2 = model(test_input)
    
    # 计算概率
    probs = F.softmax(final_logits[0], dim=0)
    
    print("="*60)
    print("模型输出测试")
    print("="*60)
    print(f"Final logits shape: {final_logits.shape}")
    print(f"Final logits range: [{final_logits.min():.4f}, {final_logits.max():.4f}]")
    print(f"Final logits mean: {final_logits.mean():.4f}")
    print(f"Final logits std: {final_logits.std():.4f}")
    print()
    print(f"Probabilities shape: {probs.shape}")
    print(f"Max probability: {probs.max():.4f}")
    print(f"Min probability: {probs.min():.6f}")
    print(f"Top-5 probabilities: {probs.topk(5).values.tolist()}")
    print(f"Top-5 classes: {probs.topk(5).indices.tolist()}")
    print()
    
    # 检查权重融合网络
    print("分支 logits 统计:")
    print(f"  Global logits range: [{logits_g.min():.4f}, {logits_g.max():.4f}]")
    print(f"  Local1 logits range: [{logits_l1.min():.4f}, {logits_l1.max():.4f}]")
    print(f"  Local2 logits range: [{logits_l2.min():.4f}, {logits_l2.max():.4f}]")
    print()
    
    if probs.max() < 0.02:
        print("⚠️  警告：最大概率 < 2%，模型输出接近均匀分布！")
        print("   这说明模型没有学到有效特征，可能的原因：")
        print("   1. checkpoint 是训练早期的（还没收敛）")
        print("   2. 权重加载有问题")
        print("   3. 模型架构和训练时不匹配")
    elif probs.max() > 0.9:
        print("✓ 模型输出正常，有明确的预测偏好")
    else:
        print(f"⚠️  模型置信度较低（最大 {probs.max():.2%}），可能需要更多训练")
    
    print("="*60)
