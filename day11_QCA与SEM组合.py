# -*- coding: utf-8 -*-
"""
Day 11 ｜ QCA × 结构方程模型：PLS-SEM + NCA + fsQCA 三角互证
数据：250 份问卷，4 个外生潜变量（各 3 个 Likert 题项）+ 结果潜变量
真实机制：Y 由 min(X1,X2) 或 min(X3,1-X4) 组态驱动；X1 兼有天花板必要性
流程：量表得分（题项均值近似）→ 路径回归 → NCA 瓶颈 → fsQCA 组态 → 三角互证
产出：
  figs/fig_day11_path.png      路径系数图
  figs/fig_day11_triangle.png  三角互证对照热力表
运行：python day11_QCA与SEM组合.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import statsmodels.api as sm
import qca_core as qc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260902)

# ---------------- 1. 模拟问卷数据（潜变量 + 测量题项） ----------------
n = 250
lat = {c: rng.random(n) for c in ["X1", "X2", "X3", "X4"]}
y_lat = np.maximum(np.minimum(lat["X1"], lat["X2"]),
                   np.minimum(lat["X3"], 1 - lat["X4"]))
y_lat = np.clip(0.15 + 0.8 * y_lat + rng.normal(0, 0.05, n), 0, 1)
names = {"X1": "数字化", "X2": "人才", "X3": "政策", "X4": "管制", "Y": "绩效"}
data = {}
for lv, val in list(lat.items()) + [("Y", y_lat)]:
    for j in range(3):                      # 每个潜变量 3 个 Likert 题项
        loading = 0.75 + 0.1 * rng.random()
        item = loading * val + np.sqrt(1 - loading ** 2) * rng.normal(0, 0.35, n)
        data["%s_%d" % (lv, j + 1)] = np.clip(1 + 6 * (item - item.min())
                                              / (item.max() - item.min()), 1, 7)
df_items = pd.DataFrame(data)
df_items.to_csv(os.path.join(HERE, "day11_data.csv"), index=False, encoding="utf-8-sig")

# ---------------- 2. 潜变量得分（题项均值近似，SmartPLS 可复算正式得分） ----------------
df = pd.DataFrame({lv: df_items[[c for c in df_items.columns if c.startswith(lv)]].mean(axis=1)
                   for lv in ["X1", "X2", "X3", "X4", "Y"]})
for lv in df.columns:
    df[lv + "_m"] = qc.calibrate(df[lv], *np.percentile(df[lv], [95, 50, 5]))

# ---------------- 3. 路径回归（SEM-lite） ----------------
X = sm.add_constant(df[["X1_m", "X2_m", "X3_m", "X4_m"]])
m_sem = sm.OLS(df["Y_m"], X).fit()
print("路径回归："); print(m_sem.summary2().tables[1].round(3).to_string())

# ---------------- 4. NCA 瓶颈分析 ----------------
print("\nNCA 效应量与置换检验：")
nca_res = {}
for lv in ["X1", "X2", "X3", "X4"]:
    d, p = qc.nca_permutation(df[lv + "_m"].values, df["Y_m"].values, n_perm=300)
    nca_res[lv] = (d, p)
    print("  %s（%s）：d=%.3f，p=%.4f" % (lv, names[lv], d, p))

# ---------------- 5. fsQCA 组态 ----------------
conds = ["X1_m", "X2_m", "X3_m", "X4_m"]
tt = qc.truth_table(df, conds, "Y_m", n_th=2, cons_th=0.8, crisp=False)
sol = qc.three_solutions(tt, conds, directional={"X1_m": 1, "X2_m": 1, "X3_m": 1, "X4_m": -1})
metrics, sol_cons, sol_cov = qc.solution_metrics(df, sol["中间解"], conds, "Y_m")
print("\nfsQCA 中间解：", sol["中间解"])
print(metrics.to_string()); print("解一致性 %.3f 覆盖度 %.3f" % (sol_cons, sol_cov))

# ---------------- 6. 图1：路径系数图 ----------------
fig, ax = plt.subplots(figsize=(9.4, 5.6), dpi=300)
ax.axis("off")
ax.add_patch(FancyBboxPatch((4.6, 0.6), 2.2, 1.0, boxstyle="round,pad=0.1",
                            facecolor="#DD8452", edgecolor="#444444"))
ax.text(5.7, 1.1, "Y 绩效\n隶属度", ha="center", va="center", fontsize=11, weight="bold")
pos = {"X1": (0.6, 3.4), "X2": (0.6, 2.3), "X3": (0.6, 1.2), "X4": (0.6, 0.1)}
for lv, (x, y) in pos.items():
    ax.add_patch(FancyBboxPatch((x, y), 2.0, 0.8, boxstyle="round,pad=0.1",
                                facecolor="#C3CDE6", edgecolor="#444444"))
    ax.text(x + 1.0, y + 0.4, "%s %s" % (lv, names[lv]), ha="center", va="center",
            fontsize=11, weight="bold")
    coef = m_sem.params[lv + "_m"]; p = m_sem.pvalues[lv + "_m"]
    sig = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.1 else "ns"))
    ar = FancyArrowPatch((x + 2.1, y + 0.4), (4.55, 1.1),
                         arrowstyle="->", lw=1.8, color="#4C72B0",
                         connectionstyle="arc3,rad=0.08")
    ax.add_patch(ar)
    ax.text((x + 2.1 + 4.55) / 2, (y + 0.4 + 1.1) / 2 + 0.18, "β=%.3f%s" % (coef, sig),
            fontsize=10, color="#1a5fb4")
ax.text(3.4, 4.4, "PLS-SEM 路径模型（量表得分近似）", fontsize=13, weight="bold")
ax.set_xlim(0, 7.6); ax.set_ylim(-0.2, 4.8)
fig.savefig(os.path.join(FIG, "fig_day11_path.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day11_path.png")

# ---------------- 7. 图2：三角互证对照热力表 ----------------
verdicts = pd.DataFrame(index=["X1 数字化", "X2 人才", "X3 政策", "X4 管制"],
                        columns=["SEM 路径", "NCA 必要性", "fsQCA 组态角色"])
for i, lv in enumerate(["X1", "X2", "X3", "X4"]):
    p = m_sem.pvalues[lv + "_m"]
    verdicts.iloc[i, 0] = "显著" if p < 0.05 else "不显著"
    d, pv = nca_res[lv]
    # 按 Dul(2016) 标准 d<0.1 属弱效应；此处以置换检验显著性判定"弱瓶颈"
    verdicts.iloc[i, 1] = "弱必要(d=%.2f*)" % d if pv < 0.05 else "非必要"
    role = set()
    for s in sol["中间解"]:
        for t in s.split("*"):
            if t.lstrip("~") == lv + "_m":
                role.add("存在" if "~" not in t else "缺失")
    verdicts.iloc[i, 2] = "/".join(sorted(role)) if role else "无关"
print("\n三角互证表："); print(verdicts.to_string())

fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=300)
mat = np.zeros((4, 3))
for i in range(4):
    for j in range(3):
        v = verdicts.iloc[i, j]
        # 显著 / 弱必要 / 组态中"存在"（含"存在/缺失"双重角色）均视为该方法下成立
        mat[i, j] = 1.0 if (v == "显著" or v.startswith("弱必要") or "存在" in v) else 0.15
ax.imshow(mat, cmap="Blues", vmin=0, vmax=1.2, aspect="auto")
for i in range(4):
    for j in range(3):
        ax.text(j, i, verdicts.iloc[i, j], ha="center", va="center", fontsize=11,
                color="white" if mat[i, j] > 0.5 else "#555555")
ax.set_xticks(range(3)); ax.set_xticklabels(verdicts.columns, fontsize=11)
ax.set_yticks(range(4)); ax.set_yticklabels(verdicts.index, fontsize=11)
ax.set_title("三角互证：同一条件的三种方法视角", fontsize=13)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day11_triangle.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day11_triangle.png")
