# -*- coding: utf-8 -*-
"""
Day 1 ｜ 为什么"净效应"解释不了复杂世界？——组态思维与 QCA 总览
产出：
  figs/fig_day01_symmetry.png  对称线性关系 vs 非对称充分关系对比散点
  figs/fig_day01_family.png    QCA 家族谱系图
运行：python day01_组态思维总览.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260823)

# ---------------------------------------------------------------- 图1：对称 vs 非对称
n = 200
# 左：对称线性关系（回归的世界）
x1 = rng.random(n)
y1 = 0.15 + 0.7 * x1 + rng.normal(0, 0.08, n)
# 右：充分但非必要关系（QCA 的世界）：X 高则 Y 必高，X 低 Y 可高可低
x2 = rng.random(n)
y2 = np.where(x2 > 0.5,
              np.clip(0.55 + 0.4 * rng.random(n), 0, 1),   # X 高 → Y 高
              rng.random(n))                                # X 低 → Y 任意
# 加一点真实感噪声
y2 = np.clip(y2 + rng.normal(0, 0.03, n), 0, 1)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=300)
axes[0].scatter(x1, y1, s=18, alpha=0.6, color="#4C72B0", edgecolors="none")
b, a = np.polyfit(x1, y1, 1)
xs = np.linspace(0, 1, 50)
axes[0].plot(xs, a + b * xs, color="#C44E52", lw=2)
axes[0].set_title("对称的线性关系（回归的视角）", fontsize=13)
axes[0].set_xlabel("条件 X（如研发投入）"); axes[0].set_ylabel("结果 Y（如企业绩效）")
axes[0].annotate("X 与 Y 同涨同落\n相关系数 r = %.2f" % np.corrcoef(x1, y1)[0, 1],
                 xy=(0.05, 0.9), fontsize=10, color="#555555")

axes[1].scatter(x2, y2, s=18, alpha=0.6, color="#55A868", edgecolors="none")
axes[1].axvline(0.5, ls="--", color="#999999", lw=1)
axes[1].fill_between([0.5, 1], 0.55, 1.0, alpha=0.12, color="#55A868")
axes[1].set_title("非对称的充分关系（QCA 的视角）", fontsize=13)
axes[1].set_xlabel("条件 X（如研发投入）"); axes[1].set_ylabel("结果 Y（如企业绩效）")
axes[1].annotate("X 高 → Y 几乎必高（充分）\n但 X 低时 Y 可高可低（非必要）\n散点呈「左上三角」形态",
                 xy=(0.03, 0.72), fontsize=10, color="#2d5f3f")
axes[1].annotate("相关系数仅 r = %.2f\n回归会低估这条规律" % np.corrcoef(x2, y2)[0, 1],
                 xy=(0.52, 0.06), fontsize=10, color="#8c2d2d")
for ax in axes:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day01_symmetry.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day01_symmetry.png  对称 r=%.2f vs 非对称 r=%.2f"
      % (np.corrcoef(x1, y1)[0, 1], np.corrcoef(x2, y2)[0, 1]))

# ---------------------------------------------------------------- 图2：QCA 家族谱系图
fig, ax = plt.subplots(figsize=(11, 6.2), dpi=300)
ax.axis("off")

def box(x, y, text, fc, w=2.55, h=0.62, fs=10):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h,
                               facecolor=fc, edgecolor="#444444", lw=1.1,
                               zorder=3, joinstyle="round"))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4)

def link(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-", color="#777777", lw=1.2), zorder=1)

box(5.5, 5.5, "QCA 定性比较分析\n（集合论 × 组态思维）", "#DD8452", w=3.4, h=0.8, fs=12)

# 三大经典分支 + 基础工具
box(1.4, 4.1, "csQCA 清晰集\n0/1 二分 · 中小样本", "#C3CDE6", w=2.3)
box(4.15, 4.1, "fsQCA 模糊集\n[0,1] 隶属度 · 最主流", "#C3CDE6", w=2.3)
box(6.9, 4.1, "mvQCA 多值集\n多类别有序条件", "#C3CDE6", w=2.3)
box(9.65, 4.1, "NCA 必要条件分析\nDul 2016 (ORM)", "#C3CDE6", w=2.3)
for x in (1.4, 4.15, 6.9, 9.65):
    link(5.5, 5.1, x, 4.45)

# 前沿分支
box(2.5, 2.5, "面板/动态 QCA\nGarcia-Castro & Ariño 2016", "#EFE3C7")
box(5.5, 2.5, "时间序列 QCA\nTQCA/TS-QCA", "#EFE3C7")
box(8.5, 2.5, "稳健性与统计推断\n置换检验 · BRS\nChiu & Xu 2023 (JOP)", "#EFE3C7", h=0.86)
for x in (2.5, 5.5, 8.5):
    link(5.5, 3.78, x, 2.9)

# 组合应用
box(1.6, 0.9, "× 回归分析", "#D7E8D4")
box(3.5, 0.9, "× PLS-SEM", "#D7E8D4")
box(5.4, 0.9, "× 机器学习", "#D7E8D4")
box(7.3, 0.9, "× 案例研究", "#D7E8D4")
box(9.3, 0.9, "收官：写作模板\n与知识地图", "#D7E8D4")
for x in (1.6, 3.5, 5.4, 7.3, 9.3):
    link(5.5, 2.05, x, 1.25)

ax.text(5.5, 6.25, "QCA 方法家族谱系（本系列 14 天学习地图）",
        ha="center", fontsize=14, weight="bold")
ax.text(0.15, 3.28, "基础篇 Day1–5", fontsize=10, color="#4C72B0", rotation=90)
ax.text(0.15, 1.68, "前沿篇 Day6–9", fontsize=10, color="#937860", rotation=90)
ax.text(10.75, 0.62, "组合篇 Day10–14", fontsize=10, color="#3a7d44", rotation=270)
ax.set_xlim(0, 11); ax.set_ylim(0.3, 6.6)
fig.savefig(os.path.join(FIG, "fig_day01_family.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day01_family.png")
