# -*- coding: utf-8 -*-
"""
Day 14 ｜ 收官：组态论文写作模板与 QCA 组合拳谱系
产出：
  figs/fig_day14_map.png    14 天全系列知识地图
  figs/fig_day14_radar.png  五种组合拳的适用性雷达图
运行：python day14_收官知识地图.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)

# ---------------- 图1：14 天知识地图 ----------------
days = [
    ("Day1", "组态思维\n总览", "基础"), ("Day2", "csQCA\n真值表", "基础"),
    ("Day3", "fsQCA\n校准", "基础"), ("Day4", "mvQCA\n选型", "基础"),
    ("Day5", "NCA\n必要条件", "基础"),
    ("Day6", "面板\n动态QCA", "前沿"), ("Day7", "时间序列\nTQCA", "前沿"),
    ("Day8", "稳健性\n贝叶斯", "前沿"), ("Day9", "全流程\nSOP", "前沿"),
    ("Day10", "×回归", "组合"), ("Day11", "×SEM", "组合"),
    ("Day12", "×机器学习", "组合"), ("Day13", "×案例研究", "组合"),
    ("Day14", "写作模板\n收官", "组合"),
]
phase_c = {"基础": "#C3CDE6", "前沿": "#F4E3C7", "组合": "#D7E8D4"}
fig, ax = plt.subplots(figsize=(12.5, 5.6), dpi=300)
ax.axis("off")
for i, (d, t, ph) in enumerate(days):
    x = 0.7 + (i % 7) * 1.75
    y = 3.9 if i < 7 else 1.9
    if i == 5:  # 前沿篇换行提示
        pass
    ax.add_patch(FancyBboxPatch((x - 0.72, y - 0.55), 1.44, 1.1,
                                boxstyle="round,pad=0.06",
                                facecolor=phase_c[ph], edgecolor="#444444", lw=1))
    ax.text(x, y + 0.28, d, ha="center", fontsize=10, weight="bold")
    ax.text(x, y - 0.18, t, ha="center", fontsize=9)
    if i in (0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12) and (i % 7) < 6 and i != 4:
        ax.annotate("", xy=(x + 0.95, y), xytext=(x + 0.78, y),
                    arrowprops=dict(arrowstyle="->", lw=1.2, color="#888888"))
# 阶段标注
ax.annotate("", xy=(0.7 + 4 * 1.75 + 0.95, 3.9), xytext=(0.7 + 4 * 1.75 + 0.78, 3.9),
            arrowprops=dict(arrowstyle="->", lw=1.2, color="#888888"))
ax.text(0.7, 5.15, "基础篇（Day1–5）：组态思维与三大变体", fontsize=11,
        color="#4C72B0", weight="bold")
ax.text(0.7 + 5 * 1.75, 5.15, "前沿篇（Day6–9）", fontsize=11, color="#937860", weight="bold")
ax.text(0.7, 0.75, "组合应用篇（Day10–14）：五种组合拳 + 写作模板", fontsize=11,
        color="#3a7d44", weight="bold")
ax.text(6.5, 5.9, "QCA 方法全谱系 · 14 天学习地图", ha="center", fontsize=15, weight="bold")
ax.set_xlim(-0.3, 13); ax.set_ylim(0.3, 6.3)
fig.savefig(os.path.join(FIG, "fig_day14_map.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day14_map.png")

# ---------------- 图2：五种组合拳适用性雷达图 ----------------
dims = ["大样本适配", "问卷数据适配", "机制解释力", "预测能力", "上手友好度"]
combos = {
    "QCA×回归": [5, 3, 2, 2, 5],
    "QCA×SEM": [3, 5, 3, 2, 4],
    "QCA×机器学习": [5, 3, 2, 5, 2],
    "QCA×案例研究": [2, 2, 5, 1, 3],
    "QCA×NCA": [4, 4, 4, 1, 4],
}
angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
angles += angles[:1]
fig, ax = plt.subplots(figsize=(8.4, 6.4), dpi=300, subplot_kw=dict(polar=True))
colors = ["#4C72B0", "#C44E52", "#55A868", "#DD8452", "#8172B2"]
for (name, vals), c in zip(combos.items(), colors):
    v = vals + vals[:1]
    ax.plot(angles, v, lw=2, color=c, label=name)
    ax.fill(angles, v, alpha=0.06, color=c)
ax.set_xticks(angles[:-1]); ax.set_xticklabels(dims, fontsize=11)
ax.set_yticks([1, 2, 3, 4, 5]); ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=8)
ax.set_ylim(0, 5)
ax.set_title("五种组合拳的适用性画像（1–5 分，作者评估）", fontsize=13, pad=22)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day14_radar.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day14_radar.png")

# ---------------- 写作模板与自查清单打印 ----------------
print("""
组态论文 IMRaD 写作模板：
  I 引言：组态式研究问题（"什么样的组合导致……"）
  M 方法：条件理论化 → 校准依据（附录锚点表）→ 阈值说明 → 三解策略
  R 结果：必要性表 → 真值表（附录）→ 组态解表 → 稳健性（敏感性+置换）
  D 讨论：路径命名与理论对话 → 典型案例回嵌 → 与回归结论的对照
投稿自查 12 问：见 Day 9 清单（校准有依据 / PRI / 三解 / 稳健性 / 可复现……）
""")
