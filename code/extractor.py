"""
DINOv3 多层 token 提取器 + CR-CPL attention rollout / candidate proposal 工具。

核心：
  - DINOv3MultiLayerExtractor: 手动 forward DINOv3，提取指定层 token + attention map
  - patch_eva_attentions_for_caching: monkey-patch DINOv3 (EvaAttention)，缓存 attn
  - attention_rollout: 多层 attention 累乘成 token-token 关系矩阵
  - select_candidate_pool: CR-CPL 高召回候选区域池
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# cached EvaAttention forward
# 复刻 timm.models.eva.EvaAttention.forward，但强制走 manual 路径以拿到
# softmax 后的 attn 矩阵，缓存到 self._cached_attn (detached)
# =====================================================================
def _eva_cached_attn_forward(self, x, rope=None, attn_mask=None, is_causal=False):
    """
    支持的特性：
      - 合并 qkv（self.qkv 不为 None）/ 分离 q/k/v_proj
      - q_bias/k_bias/v_bias 分离 bias
      - q_norm/k_norm
      - RoPE（rotate_half）
      - num_prefix_tokens 跳过

    速度代价：仅被 patch 的层失去 fused_attn 加速，大约 -2 ~ -3% / 层。
    """
    # 局部导入，避免顶层依赖
    from timm.layers.pos_embed_sincos import apply_rot_embed_cat

    B, N, C = x.shape

    # qkv 计算（复刻原 EvaAttention 逻辑）
    if self.qkv is not None:
        if self.q_bias is None:
            qkv = self.qkv(x)
        else:
            qkv_bias = torch.cat((self.q_bias, self.k_bias, self.v_bias))
            if self.qkv_bias_separate:
                qkv = self.qkv(x)
                qkv += qkv_bias
            else:
                qkv = F.linear(x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
    else:
        q = self.q_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)

    q, k = self.q_norm(q), self.k_norm(k)

    # RoPE：只对 patch tokens 做旋转，prefix tokens (CLS + reg) 跳过
    if rope is not None:
        npt = self.num_prefix_tokens
        half = getattr(self, 'rotate_half', False)
        q = torch.cat([q[:, :, :npt, :],
                       apply_rot_embed_cat(q[:, :, npt:, :], rope, half=half)],
                      dim=2).type_as(v)
        k = torch.cat([k[:, :, :npt, :],
                       apply_rot_embed_cat(k[:, :, npt:, :], rope, half=half)],
                      dim=2).type_as(v)

    # FORCE manual 路径：必须走 q@k 然后 softmax 才能拿到 attn
    q_scaled = q * self.scale
    attn = q_scaled @ k.transpose(-2, -1)

    # attn_mask / is_causal：训练用例下都是 None / False，简化处理
    if attn_mask is not None or is_causal:
        from timm.layers.attention import resolve_self_attn_mask, maybe_add_mask
        attn_bias = resolve_self_attn_mask(N, attn, attn_mask, is_causal=is_causal)
        attn = maybe_add_mask(attn, attn_bias)

    attn = attn.softmax(dim=-1)

    # 缓存（只在 _cache_attn=True 时）
    if getattr(self, '_cache_attn', False):
        self._cached_attn = attn.detach()  # (B, num_heads, N, N)

    attn = self.attn_drop(attn)
    x = attn @ v

    x = x.transpose(1, 2).reshape(B, N, C)
    x = self.norm(x)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


def patch_eva_attentions_for_caching(backbone, layer_indices):
    """
    给 backbone.blocks[i].attn 装 cached forward（i in layer_indices）。
    其他层保持 fused_attn 速度。
    返回 [(idx, attn), ...]，方便后续读取 _cached_attn。
    """
    patched = []
    for i in layer_indices:
        attn = backbone.blocks[i].attn
        attn.forward = _eva_cached_attn_forward.__get__(attn, type(attn))
        attn._cache_attn = True
        patched.append((i, attn))
    return patched


def attention_rollout(attns_list, head_fusion='mean'):
    """
    Abnar & Zuidema 2020 attention rollout：把多层 attention 累乘成一个矩阵。
    每层先做 (A + I) / 2 残差修正后归一化，再累乘（从浅到深）。

    Args:
        attns_list: list[L] of (B, num_heads, M, M)，从浅到深
                    M = 1 + num_reg + N_patch
        head_fusion: 'mean' / 'max'
    Returns:
        rollout: (B, M, M)，每行和 = 1
    """
    rollout = None
    for attn in attns_list:
        if head_fusion == 'mean':
            attn_h = attn.mean(dim=1)
        elif head_fusion == 'max':
            attn_h = attn.amax(dim=1)
        else:
            raise ValueError(f"head_fusion must be mean/max, got {head_fusion}")
        # 残差修正 + 重新归一化
        M = attn_h.size(-1)
        I = torch.eye(M, device=attn_h.device, dtype=attn_h.dtype).unsqueeze(0)
        attn_h = (attn_h + I) / 2
        attn_h = attn_h / attn_h.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        rollout = attn_h if rollout is None else attn_h @ rollout
    return rollout


def diverse_topk_selection(scores, K, grid_size, exclusion_radius=2):
    """
    NMS-style 选 K 个 spatially diverse 的 patch indices。
    每选一个，把它周围 ±exclusion_radius 内的 patch 排除，再选下一个。

    避免普通 topk 把 K 个全选在花朵中央同一区域的退化情况。

    Args:
        scores: (B, N) attention 分数（rollout 后 CLS 对每个 patch 的累积 attention）
        K: 选几个 part
        grid_size: patch grid 边长
        exclusion_radius: 选定后周围多少格内的 patch 不能再选
    Returns:
        selected: (B, K) long tensor of patch indices
    """
    B, N = scores.shape
    device = scores.device
    all_rows = torch.arange(N, device=device) // grid_size
    all_cols = torch.arange(N, device=device) % grid_size

    selected = torch.zeros(B, K, dtype=torch.long, device=device)
    available = torch.ones(B, N, dtype=torch.bool, device=device)

    for k in range(K):
        masked = scores.masked_fill(~available, float('-inf'))
        idx = masked.argmax(dim=-1)
        selected[:, k] = idx
        if k == K - 1:
            break
        sel_r = all_rows[idx]
        sel_c = all_cols[idx]
        d_r = (all_rows.unsqueeze(0) - sel_r.unsqueeze(1)).abs()
        d_c = (all_cols.unsqueeze(0) - sel_c.unsqueeze(1)).abs()
        too_close = (d_r <= exclusion_radius) & (d_c <= exclusion_radius)
        available = available & ~too_close
        no_available = (~available).all(dim=-1)
        if no_available.any():
            available[no_available] = True

    return selected


def select_candidate_pool(scores, K=32, grid_size=None, exclusion_radius=1):
    """
    CR-CPL candidate proposal from DINO saliency.

    This is deliberately a high-recall proposal stage. It keeps a weak spatial
    exclusion only to avoid returning many near-duplicate patches; final
    discriminative ranking is done inside the head.
    """
    if scores.dim() != 2:
        raise ValueError(f"scores must be (B, N), got {tuple(scores.shape)}")
    B, N = scores.shape
    if grid_size is None:
        grid_size = int(round(N ** 0.5))
    if grid_size * grid_size != N:
        raise ValueError(f"N={N} is not a square patch grid")
    K = min(max(int(K), 0), N)
    if K == 0:
        return torch.empty(B, 0, dtype=torch.long, device=scores.device)
    return diverse_topk_selection(
        scores,
        K=K,
        grid_size=grid_size,
        exclusion_radius=max(int(exclusion_radius), 0),
    )


class DINOv3MultiLayerExtractor(nn.Module):
    """
    手动 forward DINOv3 ViT，提取指定层的 token 输出。

    DINOv3 关键点：
      - patch_embed 输出 [B, H, W, D]（保留 2D 结构）
      - _pos_embed 返回 (token_seq, rot_pos_embed)，使用 RoPE 位置编码
      - 每个 block 需要接受 rope= 参数
      - 前缀顺序：[CLS, reg_0, ..., reg_{R-1}, patch_0, ..., patch_{N-1}]
    """
    def __init__(self, backbone, layer_indices=(5, 8, 11), enable_attn_cache=False):
        super().__init__()
        self.backbone = backbone
        self.layer_indices = sorted(set(layer_indices))
        # 推断 register tokens 数量（DINOv3-B 默认 4 个）
        if hasattr(backbone, 'reg_token') and backbone.reg_token is not None:
            self.num_reg_tokens = int(backbone.reg_token.shape[1])
        else:
            self.num_reg_tokens = int(getattr(backbone, 'num_reg_tokens', 0) or 0)
        self.rope_mixed = bool(getattr(backbone, 'rope_mixed', False))

        self.enable_attn_cache = enable_attn_cache
        self._patched_attns = []
        if enable_attn_cache:
            self._patched_attns = patch_eva_attentions_for_caching(
                backbone, self.layer_indices,
            )

    def forward(self, x, return_attns=False):
        b = self.backbone

        # 1. Patch embed -> [B, H, W, D]
        x = b.patch_embed(x)

        # 2. _pos_embed 返回 (token_seq, rot_pos_embed)
        pe_out = b._pos_embed(x)
        if isinstance(pe_out, tuple):
            x, rot_pos_embed = pe_out
        else:
            x, rot_pos_embed = pe_out, None

        # 3. patch_drop / norm_pre（这些属性可能是 Identity）
        pd = getattr(b, 'patch_drop', None)
        if pd is not None and not isinstance(pd, nn.Identity):
            x = pd(x)
        npre = getattr(b, 'norm_pre', None)
        if npre is not None and not isinstance(npre, nn.Identity):
            x = npre(x)

        # 4. Transformer blocks（必须传 rope）
        outs = []
        max_idx = self.layer_indices[-1]
        for i, blk in enumerate(b.blocks):
            if rot_pos_embed is not None:
                if self.rope_mixed:
                    x = blk(x, rope=rot_pos_embed[i])
                else:
                    x = blk(x, rope=rot_pos_embed)
            else:
                x = blk(x)
            if i in self.layer_indices:
                # 只对最后层套 final norm，中间层保持 raw
                if i == len(b.blocks) - 1 and hasattr(b, 'norm'):
                    outs.append(b.norm(x))
                else:
                    outs.append(x)
            if i == max_idx:
                break

        if return_attns:
            assert self.enable_attn_cache, \
                "return_attns=True 需要在 __init__ 时设 enable_attn_cache=True"
            attns = []
            for i, attn in self._patched_attns:
                cached = getattr(attn, '_cached_attn', None)
                assert cached is not None, \
                    f"layer {i} attention 未缓存，可能 forward 没经过这层或 _cache_attn=False"
                attns.append(cached)
            return outs, attns

        return outs

    def split_cls_patch(self, tokens):
        """分离 CLS 和 patch tokens，跳过 register tokens"""
        cls = tokens[:, 0]
        start = 1 + self.num_reg_tokens
        patches = tokens[:, start:]
        return cls, patches

