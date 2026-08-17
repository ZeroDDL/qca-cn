# -*- coding: utf-8 -*-
"""
Day 5 ｜ 必要条件分析：QCA 内置必要性检验 + NCA 天花板
数据：400 个观测，X1 为必要条件（天花板效应），X2 为普通条件
产出：
  figs/fig_day05_ceiling.png    NCA 散点 + CR/CE-FH 天花板线
  figs/fig_day05_bottleneck.png 瓶颈水平表（热力底纹）
  figs/fig_day05_bubble.png     QCA 必要性气泡图（对照）
运行：python day05_必要条件分析NCA.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qca_core as qc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260827)

# ---------------- 1. 模拟"天花板"数据 ----------------
n = 400
X1 = rng.random(n)                          # 必要条件：政府效率
ceiling = 0.25 + 0.70 * X1                  # Y 的上限随 X1 线性抬升
Y = ceiling * (0.35 + 0.65 * rng.random(n)) # 观测落在天花板之下
Y = np.clip(Y + rng.normal(0, 0.015, n), 0, 1)
X2 = rng.random(n)   # 普通条件（市场规模）：与结果无系统关系，既不必要也不充分
df = pd.DataFrame({"X1": X1, "X2": X2, "Y": Y})
df.to_csv(os.path.join(HERE, "day05_data.csv"), index=False, encoding="utf-8-sig")

# ---------------- 2. NCA 分析 ----------------
r1 = qc.nca_ceiling(X1, Y)
d1, p1 = qc.nca_permutation(X1, Y, n_perm=500)
r2 = qc.nca_ceiling(X2, Y)
d2, p2 = qc.nca_permutation(X2, Y, n_perm=500)
print("X1（政府效率）：d_cefh=%.3f  d_cr=%.3f  置换检验 p=%.4f" % (r1["d_cefh"], r1["d_cr"], p1))
print("X2（市场规模）：d_cefh=%.3f  d_cr=%.3f  置换检验 p=%.4f" % (r2["d_cefh"], r2["d_cr"], p2))
bn = qc.nca_bottleneck(X1, Y)
print("瓶颈水平表（X1）："); print(bn.to_string(index=False))

# QCA 内置必要性检验（对照）
nec = qc.necessity_table({"X1_政府效率": X1, "X2_市场规模": X2}, Y)
print("QCA 必要性检验：", nec)

# ---------------- 3. 图1：散点 + 天花板 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=300)
for ax, X, r, d, p, name in [(axes[0], X1, r1, d1, p1, "X1 政府效率（必要条件）"),
                             (axes[1], X2, r2, d2, p2, "X2 市场规模（非必要）")]:
    ax.scatter(X, Y, s=14, alpha=0.45, color="#4C72B0", edgecolors="none")
    # CE-FH 阶梯
    ax.step(r["ux"], r["ey"], where="post", color="#C44E52", lw=2, label="CE-FH 阶梯包络")
    xs = np.linspace(r["ux"].min(), r["ux"].max(), 50)
    ax.plot(xs, r["slope"] * xs + r["intercept"], color="#1a7a4a", lw=2,
            ls="--", label="CR 线性天花板")
    ax.fill_between(r["ux"], r["ey"], 1.0, alpha=0.10, color="#C44E52")
    ax.set_title("%s\nd = %.3f（置换检验 p = %.3f%s）" %
                 (name, d, p, "，显著" if p < 0.05 else "，不显著"), fontsize=11)
    ax.set_xlabel("条件 X 隶属度"); ax.set_ylabel("结果 Y 隶属度")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("NCA 天花板分析：左上空白区越大，必要性越强", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day05_ceiling.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day05_ceiling.png")

# ---------------- 4. 图2：瓶颈水平表 ----------------
fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=300)
vals = bn["条件X最低要求"].values.astype(float)
levels = bn["结果水平Y"].values
colors = plt.cm.RdYlGn_r(vals / max(vals.max(), 1e-9))
ax.barh(levels[::-1], vals[::-1], color=colors[::-1], edgecolor="#666666")
for i, (lv, v) in enumerate(zip(levels[::-1], vals[::-1])):
    ax.text(v + 0.012, i, "%.2f" % v, va="center", fontsize=9)
ax.set_xlabel("所需 X1（政府效率）最低隶属度")
ax.set_title("瓶颈水平表：想要多高的 Y，先要多少 X1", fontsize=12)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day05_bottleneck.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day05_bottleneck.png")

# ---------------- 5. 图3：QCA 必要性气泡图（对照） ----------------
fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=300)
for name, (cons, cov) in nec.items():
    ax.scatter(cov, cons, s=140 + 900 * cons, alpha=0.65,
               color="#b03a2e" if cons >= 0.9 else "#4C72B0", edgecolors="white")
    ax.annotate(name, (cov, cons), ha="center", va="center", fontsize=10, weight="bold")
ax.axhline(0.9, ls="--", color="#b03a2e", lw=1.2)
ax.text(0.55, 0.915, "QCA 必要性阈值（0.9）", fontsize=9, color="#b03a2e")
ax.set_xlabel("必要性覆盖度"); ax.set_ylabel("必要性一致性")
ax.set_xlim(0.5, 1.05); ax.set_ylim(0.55, 1.02)
ax.set_title("对照：QCA 内置必要性检验只看「有无」，NCA 看「程度」", fontsize=12)
ax.spines[["top", "right"]].set_visible(False)
fig.subplots_adjust(left=0.15)
fig.savefig(os.path.join(FIG, "fig_day05_bubble.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day05_bubble.png")
