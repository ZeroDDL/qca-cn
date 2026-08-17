# -*- coding: utf-8 -*-
"""
Day 8 ｜ QCA 的稳健性与推断：敏感性扫描 + 置换检验 + 贝叶斯后验
数据：复用 Day 3 生成机制（A*B + C*~D），n=300
产出：
  figs/fig_day08_sensitivity.png  阈值×锚点敏感性扫描热力图
  figs/fig_day08_permutation.png  置换检验分布图
  figs/fig_day08_bayes.png        组态一致性的贝叶斯后验密度
运行：python day08_稳健性与贝叶斯规则集.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import qca_core as qc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260830)

# ---------------- 1. 数据（同 Day 3 机制） ----------------
n = 300
conds = ["A", "B", "C", "D", "E"]
raw = {c: np.clip(rng.normal(4, 1.2, n), 1, 7) for c in conds}
m0 = {c: qc.calibrate(raw[c], 6.2, 4.0, 1.8) for c in conds}
y_lat = np.maximum(np.minimum(m0["A"], m0["B"]), np.minimum(m0["C"], 1 - m0["D"]))
y_lat = np.clip(y_lat + rng.normal(0, 0.05, n), 0, 1)
Y_m = qc.calibrate(np.clip(20 + 75 * y_lat, 0, 100), 85, 55, 30)
df = pd.DataFrame({c: m0[c] for c in conds}); df["Y"] = Y_m

def run_qca(frame, cons_th, n_th):
    tt = qc.truth_table(frame, conds, "Y", n_th=n_th, cons_th=cons_th, crisp=False)
    sol = qc.three_solutions(tt, conds)
    return set(sol["中间解"])

base_sol = run_qca(df, 0.8, 2)
print("基准中间解：", base_sol)

# ---------------- 2. 敏感性扫描：一致性阈值 × 频数阈值 × 校准锚点 ----------------
grid_cons = [0.75, 0.80, 0.85]
grid_n = [1, 2, 3]
grid_anchor = [0.95, 1.00, 1.05]     # 校准锚点 ±5%

def jaccard(s1, s2):
    return len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 1.0

sim_th = np.zeros((3, 3))
for i, ct in enumerate(grid_cons):
    for j, nt in enumerate(grid_n):
        sim_th[i, j] = jaccard(base_sol, run_qca(df, ct, nt))
sim_an = np.zeros(3)
for k, sc in enumerate(grid_anchor):
    msc = {c: qc.calibrate(raw[c], 6.2 * sc, 4.0, 1.8) for c in conds}
    dfs = pd.DataFrame({c: msc[c] for c in conds}); dfs["Y"] = Y_m
    sim_an[k] = jaccard(base_sol, run_qca(dfs, 0.8, 2))
print("阈值扫描 Jaccard 相似度矩阵：\n", np.round(sim_th, 3))
print("锚点扰动 Jaccard 相似度：", np.round(sim_an, 3))

# ---------------- 3. 置换检验（Braumoeller 2015）----------------
sols = list(base_sol)
covered = np.zeros(n)
for s in sols:
    Xm = np.ones(n)
    for term in s.split("*"):
        neg = term.startswith("~"); x = df[term.lstrip("~")].values
        Xm = np.minimum(Xm, 1 - x if neg else x)
    covered = np.maximum(covered, Xm)
cons_obs = qc.consistency_suff(covered, df["Y"].values)
n_perm = 500
perm = np.array([qc.consistency_suff(covered, rng.permutation(df["Y"].values))
                 for _ in range(n_perm)])
p_val = (np.sum(perm >= cons_obs) + 1) / (n_perm + 1)
print("解的一致性 %.3f，置换检验 p = %.4f" % (cons_obs, p_val))

# ---------------- 4. 贝叶斯后验（BRS 思想的轻量版） ----------------
post = []
for s in sols:
    Xm = np.ones(n)
    for term in s.split("*"):
        neg = term.startswith("~"); x = df[term.lstrip("~")].values
        Xm = np.minimum(Xm, 1 - x if neg else x)
    suc = np.minimum(Xm, df["Y"].values).sum()
    tot = Xm.sum()
    post.append((s, 1 + suc, 1 + tot - suc))     # Beta(1,1) 先验 → 后验

# ---------------- 5. 图1：敏感性扫描 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
im = axes[0].imshow(sim_th, cmap="RdYlGn", vmin=0.4, vmax=1.0)
axes[0].set_xticks(range(3)); axes[0].set_xticklabels(["n≥%d" % v for v in grid_n])
axes[0].set_yticks(range(3)); axes[0].set_yticklabels(["%.2f" % v for v in grid_cons])
for i in range(3):
    for j in range(3):
        axes[0].text(j, i, "%.2f" % sim_th[i, j], ha="center", va="center", fontsize=11)
axes[0].set_title("阈值敏感性：与基准解的 Jaccard 相似度", fontsize=12)
axes[0].set_xlabel("频数阈值"); axes[0].set_ylabel("一致性阈值")
axes[1].bar(["-5%", "基准", "+5%"], sim_an, 0.5,
            color=["#C44E52", "#4C72B0", "#C44E52"])
for i, v in enumerate(sim_an):
    axes[1].text(i, v + 0.02, "%.2f" % v, ha="center", fontsize=11)
axes[1].set_ylim(0, 1.1); axes[1].set_ylabel("Jaccard 相似度")
axes[1].set_title("校准锚点 ±5% 扰动下的解稳定性", fontsize=12)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day08_sensitivity.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day08_sensitivity.png")

# ---------------- 6. 图2：置换检验分布 ----------------
fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=300)
ax.hist(perm, bins=40, color="#C3CDE6", edgecolor="white", density=True)
ax.axvline(cons_obs, color="#C44E52", lw=2.2)
ax.text(cons_obs + 0.004, ax.get_ylim()[1] * 0.85,
        "真实解一致性 = %.3f\np = %.4f" % (cons_obs, p_val), fontsize=11, color="#C44E52")
ax.set_xlabel("置换样本的解一致性"); ax.set_ylabel("密度")
ax.set_title("置换检验：真实组态 vs 500 次随机打乱", fontsize=13)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day08_permutation.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day08_permutation.png")

# ---------------- 7. 图3：贝叶斯后验密度 ----------------
fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=300)
xs = np.linspace(0.6, 1.0, 400)
colors = ["#4C72B0", "#C44E52", "#55A868"]
for j, (s, a, b) in enumerate(post):
    ax.plot(xs, stats.beta.pdf(xs, a, b), lw=2.2, color=colors[j % 3],
            label="%s（后验均值 %.3f）" % (s.replace("*", "×").replace("~", "非"), a / (a + b)))
    ci = stats.beta.ppf([0.025, 0.975], a, b)
    ax.fill_between(xs, 0, stats.beta.pdf(xs, a, b),
                    where=(xs >= ci[0]) & (xs <= ci[1]), alpha=0.12, color=colors[j % 3])
ax.set_xlabel("充分性一致性"); ax.set_ylabel("后验密度")
ax.set_title("组态一致性的贝叶斯后验（Beta 先验 → 后验，阴影为 95% 可信区间）", fontsize=12)
ax.legend(fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day08_bayes.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day08_bayes.png")
for s, a, b in post:
    print("组态 %-8s 后验均值 %.3f，95%% CI [%.3f, %.3f]"
          % (s, a / (a + b), *stats.beta.ppf([0.025, 0.975], a, b)))
