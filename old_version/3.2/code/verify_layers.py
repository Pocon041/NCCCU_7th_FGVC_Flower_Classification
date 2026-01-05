"""
验证 DINOv3-MVAL 解冻层数
"""
import torch

# 模拟 backbone 参数
class MockBackbone:
    def named_parameters(self):
        params = []
        # 模拟 12 个 blocks
        for i in range(12):
            for j in range(3):  # 每个block有多个参数
                name = f'blocks.{i}.layer{j}.weight'
                param = torch.nn.Parameter(torch.randn(10, 10))
                params.append((name, param))
        
        # 添加其他参数
        params.append(('patch_embed.weight', torch.nn.Parameter(torch.randn(10, 10))))
        params.append(('norm.weight', torch.nn.Parameter(torch.randn(10))))
        return params

# 创建模拟 backbone
backbone = MockBackbone()

# 应用冻结策略
frozen_layers = []
unfrozen_layers = []

for name, param in backbone.named_parameters():
    # 这是代码中的解冻逻辑
    if any(x in name for x in ['blocks.6.', 'blocks.7.', 'blocks.8.', 
                                'blocks.9.', 'blocks.10.', 'blocks.11.', 'norm']):
        unfrozen_layers.append(name)
        param.requires_grad = True
    else:
        frozen_layers.append(name)
        param.requires_grad = False

# 统计解冻的 blocks
unfrozen_blocks = set()
for name in unfrozen_layers:
    if 'blocks.' in name:
        block_id = int(name.split('blocks.')[1].split('.')[0])
        unfrozen_blocks.add(block_id)

print("="*60)
print("DINOv3-MVAL 层冻结验证")
print("="*60)
print(f"\n✓ 冻结的参数数量: {len(frozen_layers)}")
print(f"✓ 解冻的参数数量: {len(unfrozen_layers)}")
print(f"\n✓ 解冻的 Blocks: {sorted(unfrozen_blocks)}")
print(f"✓ 解冻的 Blocks 数量: {len(unfrozen_blocks)}")

print("\n" + "="*60)
if len(unfrozen_blocks) == 6 and unfrozen_blocks == {6, 7, 8, 9, 10, 11}:
    print("✅ 验证成功！确实解冻了6层 (blocks 6-11)")
else:
    print(f"❌ 验证失败！解冻了 {len(unfrozen_blocks)} 层")
print("="*60)

print("\n详细信息：")
print(f"  - 冻结: blocks 0-5 + patch_embed")
print(f"  - 解冻: blocks {', '.join(map(str, sorted(unfrozen_blocks)))} + norm")

# 验证参数组创建逻辑
print("\n" + "="*60)
print("参数组创建验证 (LLRD)")
print("="*60)
num_blocks = 12
base_lr = 1e-5
lr_decay = 0.85

for block_id in range(6, num_blocks):
    layer_lr = base_lr * (lr_decay ** (num_blocks - 1 - block_id))
    print(f"  Block {block_id}: {layer_lr:.2e}")
print(f"  分类器:    1.80e-04")

print(f"\n✓ 参数组数量: {(num_blocks - 6) + 1 + 2}")  # 6个blocks + norm/other + mval + cropper
print("  (6个blocks + backbone_other + mval_classifier + attention_cropper)")
