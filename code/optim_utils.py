"""
优化器相关工具：
  - SAM: Sharpness-Aware Minimization
  - average_checkpoints: 简单权重平均（SWA / Model-Soup uniform 版）
  - rebuild_bn_stats: SWA 后重新校准 BN running stats（ViT 用不到，留作扩展）

CLI 用法（权重平均）：
  python optim_utils.py <out_path.pth> <ckpt1> <ckpt2> [<ckpt3> ...]
"""
import os

import torch


# ===========================================================================
# SAM
# ===========================================================================
class SAM(torch.optim.Optimizer):
    """
    Sharpness-Aware Minimization
    参考: Foret et al. 2021 (https://arxiv.org/abs/2010.01412)

    用法：
        base_optimizer = torch.optim.AdamW
        optimizer = SAM(model.parameters(), base_optimizer, rho=0.05, lr=1e-4, ...)

        loss1 = loss_fn(model(x), y); loss1.backward()
        optimizer.first_step(zero_grad=True)
        loss2 = loss_fn(model(x), y); loss2.backward()
        optimizer.second_step(zero_grad=True)
    """
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group['rho'] / (grad_norm + 1e-12)
            for p in group['params']:
                if p.grad is None:
                    continue
                e_w = (torch.pow(p, 2) if group['adaptive'] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
                self.state[p]['e_w'] = e_w
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None or 'e_w' not in self.state[p]:
                    continue
                p.sub_(self.state[p]['e_w'])
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]['params'][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group['adaptive'] else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups for p in group['params']
                if p.grad is not None
            ]),
            p=2,
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


# ===========================================================================
# SWA / Model Soup
# ===========================================================================
def average_checkpoints(ckpt_paths, key='model_state_dict'):
    """
    简单权重平均（SWA / Model-Soup 的 uniform 版本）。

    Args:
        ckpt_paths: list of checkpoint file paths
        key: 训练 ckpt 中模型权重的 key；如果传入的是裸 state_dict，传 None
    Returns:
        averaged_state_dict
    """
    assert len(ckpt_paths) > 0, "至少需要一个 checkpoint"
    avg_state = None
    n = len(ckpt_paths)

    for path in ckpt_paths:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if key is not None and key in ck:
            sd = ck[key]
        else:
            sd = ck

        if avg_state is None:
            avg_state = {
                k: v.detach().clone().float() if torch.is_floating_point(v)
                else v.detach().clone()
                for k, v in sd.items()
            }
        else:
            for k, v in sd.items():
                if torch.is_floating_point(v):
                    avg_state[k] += v.detach().clone().float()
                # 非浮点（例如 num_batches_tracked）保持首个 ckpt 的值

    for k in avg_state:
        if torch.is_floating_point(avg_state[k]):
            avg_state[k] /= n

    return avg_state


def rebuild_bn_stats(model, loader, device, num_batches=50):
    """
    SWA 权重平均后重新校准 BN running stats。
    纯 LayerNorm 的 ViT 架构其实用不到，留着以防使用者加了 BN。
    """
    model.train()
    has_bn = any(
        isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))
        for m in model.modules()
    )
    if not has_bn:
        return

    # 重置 BN 的 running stats
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            m.reset_running_stats()

    with torch.no_grad():
        for i, (X, _) in enumerate(loader):
            if i >= num_batches:
                break
            X = X.to(device)
            model(X)

    model.eval()


# ===========================================================================
# CLI 入口：权重平均
# ===========================================================================
if __name__ == '__main__':
    import sys
    if len(sys.argv) < 3:
        print("用法: python optim_utils.py <out_path.pth> <ckpt1> <ckpt2> [<ckpt3> ...]")
        sys.exit(1)

    out_path = sys.argv[1]
    ckpts = sys.argv[2:]
    print(f"平均 {len(ckpts)} 个 checkpoint ...")
    for p in ckpts:
        print(f"  - {p}")

    avg_sd = average_checkpoints(ckpts, key='model_state_dict')
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    torch.save({'model_state_dict': avg_sd}, out_path)
    print(f"已保存平均权重: {out_path}")
