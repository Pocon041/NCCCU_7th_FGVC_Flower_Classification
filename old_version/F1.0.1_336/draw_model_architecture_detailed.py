# -*- coding: utf-8 -*-
"""
DINOv3-AFM 模型架构图绘制脚本 (详细版)
风格: 顶刊论文风格 (清晰、详细、专业)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np

# 设置字体和全局样式
plt.rcParams['font.family'] = ['Times New Roman', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 9
plt.rcParams['font.weight'] = 'normal'

# 颜色方案 (用户指定的顶刊配色)
COLORS = {
    'backbone': '#82B0D2',      # 蓝色 - Backbone
    'backbone_dark': '#5A9BC7',
    'attention': '#FFBE7A',     # 橙黄色 - 注意力模块
    'attention_dark': '#E5A55A',
    'spatial_att': '#FFBE7A',   # 橙黄 - 空间注意力
    'channel_att': '#FFBE7A',   # 橙黄 - 通道注意力
    'feature': '#8ECFC9',       # 青绿色 - 特征处理
    'feature_dark': '#6AB5AE',
    'fusion': '#BEB8DC',        # 淡紫 - 融合模块
    'fusion_dark': '#9990C7',
    'classifier': '#82B0D2',    # 蓝色 - 分类器
    'cbp': '#8ECFC9',           # 青绿 - CBP
    'input': '#E7DAD2',         # 米色 - 输入
    'border': '#404040',        # 深灰 - 边框
    'arrow': '#595959',         # 灰色 - 箭头
    'text': '#262626',          # 黑色 - 文字
    'dim_text': '#7F7F7F',      # 灰色 - 维度标注
    'contrastive': '#8ECFC9',   # 青绿 - 对比学习
    'local': '#FA7F6F',         # 珊瑩红 - 局部分支
}

def draw_box(ax, x, y, width, height, text, color, fontsize=7, bold=False, 
             border_color=None, linewidth=1.0, alpha=1.0):
    """绘制圆角矩形框"""
    if border_color is None:
        border_color = COLORS['border']
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        facecolor=color,
        edgecolor=border_color,
        linewidth=linewidth,
        alpha=alpha
    )
    ax.add_patch(box)
    
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=COLORS['text'], fontweight=weight, wrap=True,
            linespacing=1.2)

def draw_small_box(ax, x, y, width, height, text, color, fontsize=6):
    """绘制小型矩形框"""
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=color,
        edgecolor=COLORS['border'],
        linewidth=0.8
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=COLORS['text'])

def draw_arrow(ax, start, end, color=None, style='->', connectionstyle="arc3,rad=0", 
               linewidth=1.0, linestyle='-'):
    """绘制箭头"""
    if color is None:
        color = COLORS['arrow']
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color=color, lw=linewidth,
                               connectionstyle=connectionstyle, linestyle=linestyle))

def draw_dashed_box(ax, x, y, width, height, label, color, label_pos='top'):
    """绘制虚线框 (用于分组)"""
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor='white',
        edgecolor=color,
        linewidth=1.8,
        linestyle='--',
        alpha=0.3
    )
    ax.add_patch(box)
    if label_pos == 'top':
        ax.text(x, y + height/2 + 0.12, label, ha='center', va='bottom',
                fontsize=8, color=color, fontweight='bold')
    else:
        ax.text(x, y - height/2 - 0.12, label, ha='center', va='top',
                fontsize=8, color=color, fontweight='bold')

def draw_dim_label(ax, x, y, text, fontsize=5.5):
    """绘制维度标注"""
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=COLORS['dim_text'], style='italic',
            bbox=dict(boxstyle='round,pad=0.1', facecolor='white', 
                     edgecolor='none', alpha=0.8))

def draw_operation(ax, x, y, symbol, size=0.2):
    """绘制运算符号 (加号、乘号等)"""
    circle = Circle((x, y), size, facecolor='white', edgecolor=COLORS['border'], linewidth=0.8)
    ax.add_patch(circle)
    ax.text(x, y, symbol, ha='center', va='center', fontsize=8, fontweight='bold')

def draw_cbam_detail(ax, x, y):
    """绘制 CBAM 模块详细结构"""
    # 外框
    draw_dashed_box(ax, x, y, 3.8, 2.8, 'CBAM Module', COLORS['attention_dark'])
    
    # ELCA (通道注意力)
    draw_box(ax, x - 0.9, y + 0.8, 1.6, 0.4, 'Local MaxPool\n(3x3)', COLORS['channel_att'], fontsize=5.5)
    draw_box(ax, x + 0.9, y + 0.8, 1.6, 0.4, 'Global AvgPool', COLORS['channel_att'], fontsize=5.5)
    draw_box(ax, x, y + 0.1, 2.0, 0.4, 'Shared MLP\n(C->C/16->C)', COLORS['channel_att'], fontsize=5.5)
    draw_operation(ax, x, y - 0.3, '+', 0.12)
    draw_box(ax, x, y - 0.7, 1.2, 0.3, 'Sigmoid', COLORS['channel_att'], fontsize=5.5)
    
    # 箭头
    draw_arrow(ax, (x - 0.9, y + 0.6), (x - 0.3, y + 0.3), linewidth=0.6)
    draw_arrow(ax, (x + 0.9, y + 0.6), (x + 0.3, y + 0.3), linewidth=0.6)
    draw_arrow(ax, (x, y - 0.1), (x, y - 0.18), linewidth=0.6)
    draw_arrow(ax, (x, y - 0.42), (x, y - 0.55), linewidth=0.6)
    
    # 标签
    ax.text(x - 1.6, y + 0.5, 'ELCA', ha='center', va='center', fontsize=6, 
            color=COLORS['attention_dark'], fontweight='bold', rotation=90)

def draw_cbp_detail(ax, x, y, label='CBP'):
    """绘制 CBP 模块详细结构"""
    draw_dashed_box(ax, x, y, 2.0, 1.6, label, COLORS['cbp'].replace('B2', '4D'))
    
    # 内部结构
    draw_small_box(ax, x - 0.4, y + 0.4, 0.7, 0.3, 'Proj1', COLORS['cbp'], fontsize=5)
    draw_small_box(ax, x + 0.4, y + 0.4, 0.7, 0.3, 'Proj2', COLORS['cbp'], fontsize=5)
    draw_operation(ax, x, y, 'x', 0.1)
    draw_small_box(ax, x, y - 0.45, 1.4, 0.3, 'Sign-Sqrt + L2', COLORS['cbp'], fontsize=5)
    
    # 箭头
    draw_arrow(ax, (x - 0.4, y + 0.25), (x - 0.1, y + 0.1), linewidth=0.5)
    draw_arrow(ax, (x + 0.4, y + 0.25), (x + 0.1, y + 0.1), linewidth=0.5)
    draw_arrow(ax, (x, y - 0.1), (x, y - 0.3), linewidth=0.5)

def main():
    fig, ax = plt.subplots(1, 1, figsize=(14, 12))
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.5, 12)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # ==================== 输入 ====================
    draw_box(ax, 7, 11.3, 2.2, 0.55, 'Input Image', COLORS['input'], fontsize=9)
    draw_arrow(ax, (7, 11.0), (7, 10.6))
    
    # ==================== Backbone ====================
    draw_box(ax, 7, 10.2, 3.5, 0.6, 'DINOv3 ViT-Base', COLORS['backbone'], fontsize=9)
    draw_arrow(ax, (7, 9.9), (7, 9.5))
    
    # ==================== 多尺度特征 ====================
    draw_dashed_box(ax, 7, 8.8, 10, 1.2, 'Multi-scale Feature Extraction', COLORS['feature_dark'])
    draw_box(ax, 3.5, 8.8, 2.2, 0.55, 'Stage 9', COLORS['feature'], fontsize=9)
    draw_box(ax, 7, 8.8, 2.2, 0.55, 'Stage 10', COLORS['feature'], fontsize=9)
    draw_box(ax, 10.5, 8.8, 2.2, 0.55, 'Stage 11', COLORS['feature'], fontsize=9)
    
    draw_arrow(ax, (5.5, 9.9), (3.5, 9.1), connectionstyle="arc3,rad=0.1")
    draw_arrow(ax, (7, 9.9), (7, 9.1))
    draw_arrow(ax, (8.5, 9.9), (10.5, 9.1), connectionstyle="arc3,rad=-0.1")
    
    # ==================== CBAM ====================
    draw_box(ax, 5.5, 7.6, 3.5, 0.6, 'CBAM (ELCA + SA)', COLORS['attention'], fontsize=9)
    draw_arrow(ax, (3.5, 8.5), (4.5, 7.9), connectionstyle="arc3,rad=0.1")
    draw_arrow(ax, (7, 8.5), (5.5, 7.9))
    draw_arrow(ax, (10.5, 8.5), (6.5, 7.9), connectionstyle="arc3,rad=-0.1")
    
    # ==================== Attention Cropper ====================
    draw_box(ax, 10.5, 7.6, 2.2, 0.6, 'Attention\nCropper', COLORS['attention'], fontsize=8)
    draw_arrow(ax, (7.25, 7.6), (9.4, 7.6))
    
    # ==================== 三分支 ====================
    # 全局分支
    draw_dashed_box(ax, 3, 5.5, 3.2, 2.4, 'Global Branch', '#82B0D2')
    draw_box(ax, 3, 6.25, 2.5, 0.45, 'Features', COLORS['attention'], fontsize=8)
    draw_box(ax, 3, 5.55, 2.5, 0.45, 'GAP + CBP', COLORS['cbp'], fontsize=8)
    draw_box(ax, 3, 4.85, 2.0, 0.45, 'Classifier_G', COLORS['classifier'], fontsize=8)
    draw_arrow(ax, (4.5, 7.3), (3, 6.48), connectionstyle="arc3,rad=0.15")
    draw_arrow(ax, (3, 6.03), (3, 5.78))
    draw_arrow(ax, (3, 5.33), (3, 5.08))
    
    # 局部分支 1
    draw_dashed_box(ax, 7, 5.5, 3.2, 2.4, 'Local Branch 1', '#FA7F6F')
    draw_box(ax, 7, 6.25, 2.5, 0.45, 'Crop 60%', COLORS['input'], fontsize=8)
    draw_box(ax, 7, 5.55, 2.5, 0.45, 'Backbone + CBP', COLORS['cbp'], fontsize=8)
    draw_box(ax, 7, 4.85, 2.0, 0.45, 'Classifier_L1', COLORS['classifier'], fontsize=8)
    draw_arrow(ax, (10, 7.3), (7, 6.48), connectionstyle="arc3,rad=0.1")
    draw_arrow(ax, (7, 6.03), (7, 5.78))
    draw_arrow(ax, (7, 5.33), (7, 5.08))
    
    # 局部分支 2
    draw_dashed_box(ax, 11, 5.5, 3.2, 2.4, 'Local Branch 2', '#FA7F6F')
    draw_box(ax, 11, 6.25, 2.5, 0.45, 'Crop 40%', COLORS['input'], fontsize=8)
    draw_box(ax, 11, 5.55, 2.5, 0.45, 'Backbone + CBP', COLORS['cbp'], fontsize=8)
    draw_box(ax, 11, 4.85, 2.0, 0.45, 'Classifier_L2', COLORS['classifier'], fontsize=8)
    draw_arrow(ax, (11, 7.3), (11, 6.48))
    draw_arrow(ax, (11, 6.03), (11, 5.78))
    draw_arrow(ax, (11, 5.33), (11, 5.08))
    
    # ==================== 对比学习 ====================
    from matplotlib.patches import FancyBboxPatch
    contrastive_box = FancyBboxPatch(
        (1.2, 5.2), 11.6, 0.7,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor=COLORS['contrastive'],
        edgecolor='#6AB5AE',
        linewidth=1.5,
        linestyle='--',
        alpha=0.35
    )
    ax.add_patch(contrastive_box)
    ax.text(13.2, 5.55, 'InfoNCE', ha='left', va='center', 
            fontsize=8, color='#4A9A93')
    
    # ==================== AFM ====================
    draw_dashed_box(ax, 7, 2.5, 10, 2.0, 'Adaptive Fusion Module (AFM)', COLORS['fusion_dark'])
    
    draw_box(ax, 3, 3.1, 1.8, 0.5, 'logits_g', COLORS['fusion'], fontsize=8)
    draw_box(ax, 7, 3.1, 1.8, 0.5, 'logits_l1', COLORS['fusion'], fontsize=8)
    draw_box(ax, 11, 3.1, 1.8, 0.5, 'logits_l2', COLORS['fusion'], fontsize=8)
    
    draw_box(ax, 7, 2.1, 5, 0.5, 'Learnable Weights + Softmax', COLORS['fusion'], fontsize=8)
    
    # Classifier -> logits
    draw_arrow(ax, (3, 4.63), (3, 3.35), linewidth=1.2, color='#82B0D2')
    draw_arrow(ax, (7, 4.63), (7, 3.35), linewidth=1.2, color='#FA7F6F')
    draw_arrow(ax, (11, 4.63), (11, 3.35), linewidth=1.2, color='#FA7F6F')
    
    # logits -> Fusion
    draw_arrow(ax, (3, 2.85), (4.8, 2.3), connectionstyle="arc3,rad=0.1", linewidth=1.0)
    draw_arrow(ax, (7, 2.85), (7, 2.35), linewidth=1.0)
    draw_arrow(ax, (11, 2.85), (9.2, 2.3), connectionstyle="arc3,rad=-0.1", linewidth=1.0)
    
    # 融合公式
    ax.text(7, 1.2, r'$\hat{y} = w_g \cdot z_g + w_{l1} \cdot z_{l1} + w_{l2} \cdot z_{l2}$', 
            ha='center', va='center', fontsize=11)
    
    
    
    plt.tight_layout()
    plt.savefig('model_architecture_detailed.pdf', format='pdf', dpi=300, bbox_inches='tight')
    plt.savefig('model_architecture_detailed.png', format='png', dpi=300, bbox_inches='tight')
    plt.savefig('model_architecture_detailed.svg', format='svg', bbox_inches='tight')
    print("已保存: model_architecture_detailed.pdf, .png, .svg")
    plt.show()

if __name__ == '__main__':
    main()
