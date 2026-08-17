# -*- coding: utf-8 -*-
"""
Day 4 ｜ mvQCA 与变体选型：cs / fs / mv 三兄弟怎么选
同一批数据三种集合化：清晰集(0/1)、多值集(0/1/2)、模糊集[0,1]
对比：真值表规模、逻辑余项占比、解的规模与质量
产出：
  figs/fig_day04_compare.png       三变体真值表规模与余项占比对比
  figs/fig_day04_decisiontree.png  变体选型决策树
运行：python day04_mvQCA与变体选型.py
"""
import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import qca_core as qc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260826)

# ---------------- 1. 数据：与 Day 3 同构 ----------------
n = 300
conds = ["A", "B", "C", "D", "E"]
raw = {c: np.clip(rng.normal(4, 1.2, n), 1, 7) for c in conds}
m = {c: qc.calibrate(raw[c], 6.2, 4.0, 1.8) for c in conds}
y_lat = np.maximum(np.minimum(m["A"], m["B"]), np.minimum(m["C"], 1 - m["D"]))
y_lat = np.clip(y_lat + rng.normal(0, 0.05, n), 0, 1)
Y_m = qc.calibrate(np.clip(20 + 75 * y_lat, 0, 100), 85, 55, 30)
Y_bin = (Y_m >= 0.5).astype(int)

# 三种集合化
X_cs = {c: (m[c] >= 0.5).astype(int) for c in conds}                     # 清晰集
X_mv = {c: pd.cut(m[c], [-0.01, 1/3, 2/3, 1.01], labels=[0, 1, 2]).astype(int)
        for c in conds}                                                   # 多值集
X_fs = m                                                                  # 模糊集

def mv_truth_table(X, Y, n_th=2, cons_th=0.8, values=(0, 1, 2)):
    """多值集真值表：行=取值组合，行一致性=该组态案例的结果均值"""
    k = len(conds); rows = []
    for combo in itertools.product(values, repeat=k):
        mask = np.ones(n, bool)
        for j, v in enumerate(combo):
            mask &= (np.asarray(X[conds[j]]) == v)
        cnt = int(mask.sum())
        cons = float(Y[mask].mean()) if cnt else np.nan
        rows.append(list(combo) + [cnt, cons, int(cnt >= n_th and cons >= cons_th)])
    return pd.DataFrame(rows, columns=conds + ["n", "consistency", "include"])

# ---------------- 2. 三变体对比 ----------------
tt_cs = qc.truth_table(pd.DataFrame({**X_cs, "Y": Y_bin}), conds, "Y",
                       n_th=2, cons_th=0.8, crisp=True)
tt_mv = mv_truth_table(X_mv, Y_bin)
tt_fs = qc.truth_table(pd.DataFrame({**{c + "_m": X_fs[c] for c in conds}, "Y_m": Y_m}),
                       [c + "_m" for c in conds], "Y_m", n_th=2, cons_th=0.8, crisp=False)

def summarize(tt, name, total_rows):
    obs = int((tt["n"] > 0).sum())
    inc = int(tt["include"].sum())
    print("%s：理论行数 %d，有案例行 %d，逻辑余项占比 %.1f%%，纳入行 %d"
          % (name, total_rows, obs, 100 * (1 - obs / total_rows), inc))
    return total_rows, obs, inc

s_cs = summarize(tt_cs, "csQCA", 2 ** 5)
s_mv = summarize(tt_mv, "mvQCA", 3 ** 5)
s_fs = summarize(tt_fs, "fsQCA", 2 ** 5)

# mvQCA 逻辑最小化
# 教学性简化：此处把多值串直接交给 0/1 版 QM 算法。严格 mvQCA 最小化在合并
# 仅某一条件取值不同的两行时，应保留该条件的取值子集（如 C∈{0,1}），而非记为
# "-"（完全无关）。教学演示关注规模爆炸与解的不可解释性，结论方向不受此影响。
mv_pos = [tuple(str(int(v)) for v in r) for _, r in
          tt_mv[tt_mv["include"] == 1][conds].iterrows()]
mv_sol = qc.minimize(mv_pos, [], conds)
print("mvQCA 复杂解：", " + ".join(mv_sol))
fs_sol = qc.three_solutions(tt_fs, [c + "_m" for c in conds],
                            directional={c + "_m": d for c, d in zip(conds, [1, 1, 1, -1, 1])})
print("fsQCA 中间解：", " + ".join(fs_sol["中间解"]))
cs_sol = qc.three_solutions(tt_cs, conds,
                            directional={"A": 1, "B": 1, "C": 1, "D": -1, "E": 1})
print("csQCA 中间解：", " + ".join(cs_sol["中间解"]))

# ---------------- 3. 图1：规模与余项占比对比 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
names = ["csQCA", "mvQCA", "fsQCA"]
totals = [s_cs[0], s_mv[0], s_fs[0]]; obs = [s_cs[1], s_mv[1], s_fs[1]]
x = np.arange(3)
axes[0].bar(x - 0.18, totals, 0.36, label="理论组态数", color="#C3CDE6")
axes[0].bar(x + 0.18, obs, 0.36, label="有案例组态", color="#4C72B0")
axes[0].set_yscale("log"); axes[0].set_xticks(x); axes[0].set_xticklabels(names)
axes[0].set_ylabel("真值表行数（对数轴）"); axes[0].legend()
axes[0].set_title("mvQCA 的真值表爆炸：3^5 = 243 行", fontsize=12)
for i, (t, o) in enumerate(zip(totals, obs)):
    axes[0].text(i - 0.18, t * 1.1, str(t), ha="center", fontsize=9)
    axes[0].text(i + 0.18, o * 1.1, str(o), ha="center", fontsize=9)

rem = [100 * (1 - o / t) for t, o, _ in [s_cs, s_mv, s_fs]]
axes[1].bar(x, rem, 0.5, color=["#4C72B0", "#C44E52", "#4C72B0"])
axes[1].set_xticks(x); axes[1].set_xticklabels(names)
axes[1].set_ylabel("逻辑余项占比（%）"); axes[1].set_ylim(0, 105)
axes[1].set_title("有限多样性：mvQCA 的余项占比最高", fontsize=12)
for i, v in enumerate(rem):
    axes[1].text(i, v + 2, "%.0f%%" % v, ha="center", fontsize=10)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day04_compare.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day04_compare.png")

# ---------------- 4. 图2：选型决策树 ----------------
fig, ax = plt.subplots(figsize=(11, 6.0), dpi=300)
ax.axis("off")

def box(x, y, text, fc, w=2.9, h=0.66, fs=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.08",
                                    facecolor=fc, edgecolor="#444444", lw=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)

def arrow(x1, y1, x2, y2, lab=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.3))
    if lab:
        ax.text((x1 + x2) / 2 + 0.12, (y1 + y2) / 2, lab, fontsize=9, color="#555555")

box(5.5, 5.4, "条件是什么测量层次？", "#DD8452", w=3.4)
box(2.0, 4.2, "天然二分（0/1）？", "#C3CDE6"); arrow(4.2, 5.1, 2.6, 4.55, "二分")
box(8.8, 4.2, "连续 or 多分类？", "#C3CDE6"); arrow(6.8, 5.1, 8.2, 4.55, "连续/多类")
box(2.0, 3.0, "csQCA\n注意：二分化不丢实质信息？", "#D7E8D4"); arrow(2.0, 3.87, 2.0, 3.38, "是")
box(8.8, 3.0, "类别有实质含义\n且案例覆盖各组合？", "#C3CDE6"); arrow(8.8, 3.87, 8.8, 3.38, "多分类")
box(8.8, 1.9, "mvQCA（类别≤4）", "#D7E8D4"); arrow(8.8, 2.67, 8.8, 2.28, "是")
box(5.6, 1.9, "fsQCA（主流首选）", "#D7E8D4"); arrow(8.0, 2.67, 6.4, 2.28, "否/连续")
box(2.0, 1.0, "条件数 > 7？\n先砍条件（理论/ML 筛选）", "#F4D0D0", w=3.2)
arrow(5.6, 1.55, 3.4, 1.25); arrow(8.8, 1.55, 3.8, 1.05)
ax.text(5.5, 6.1, "QCA 变体选型决策树", ha="center", fontsize=14, weight="bold")
ax.text(5.5, 0.35, "铁律：条件越多 → 2^k 爆炸 → 有限多样性越严重 → 解越不可靠",
        ha="center", fontsize=10, color="#8c2d2d")
ax.set_xlim(0, 11); ax.set_ylim(0, 6.5)
fig.savefig(os.path.join(FIG, "fig_day04_decisiontree.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day04_decisiontree.png")
