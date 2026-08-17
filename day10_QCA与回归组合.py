# -*- coding: utf-8 -*-
"""
Day 10 ｜ QCA × 回归分析：净效应与组态效应的对话
数据：300 企业，真实机制 Y = max(min(A,B), min(C,1-D)) + 噪声
对比：OLS（含交互项）vs fsQCA 组态解
产出：
  figs/fig_day10_forest.png   回归系数森林图
  figs/fig_day10_dual.png     交互效应图 vs 组态 XY 图 对照
运行：python day10_QCA与回归组合.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import qca_core as qc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260901)

# ---------------- 1. 数据（组态机制） ----------------
n = 300
conds = ["A", "B", "C", "D", "E"]
df = pd.DataFrame({c: np.clip(rng.normal(0.5, 0.22, n), 0.02, 0.98) for c in conds})
y_lat = np.maximum(np.minimum(df.A, df.B), np.minimum(df.C, 1 - df.D))
df["Y"] = np.clip(y_lat + rng.normal(0, 0.05, n), 0, 1) * 100
df.to_csv(os.path.join(HERE, "day10_data.csv"), index=False, encoding="utf-8-sig")

# ---------------- 2. OLS：主效应 + 交互项 ----------------
m1 = smf.ols("Y ~ A + B + C + D + E", data=df).fit()
m2 = smf.ols("Y ~ A + B + C + D + E + A:B + C:D", data=df).fit()
print("=== 模型1（主效应）===")
print(m1.summary2().tables[1].round(3).to_string())
print("=== 模型2（含交互项）===")
print(m2.summary2().tables[1].round(3).to_string())

# ---------------- 3. fsQCA（同一数据，结果转为隶属度） ----------------
df["Y_m"] = df["Y"] / 100.0
tt = qc.truth_table(df, conds, "Y_m", n_th=2, cons_th=0.8, crisp=False)
sol = qc.three_solutions(tt, conds, directional={"A": 1, "B": 1, "C": 1, "D": -1, "E": 1})
metrics, sol_cons, sol_cov = qc.solution_metrics(df, sol["中间解"], conds, "Y_m")
print("fsQCA 中间解：", sol["中间解"])
print(metrics.to_string()); print("解一致性 %.3f 覆盖度 %.3f" % (sol_cons, sol_cov))

# ---------------- 4. 图1：系数森林图 ----------------
params = m2.params.drop("Intercept")
ci = m2.conf_int().drop("Intercept")
fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=300)
labels = {"A": "A 数字化", "B": "B 人才", "C": "C 政策", "D": "D 管制",
          "E": "E 规模", "A:B": "A×B 交互", "C:D": "C×D 交互"}
ypos = np.arange(len(params))[::-1]
ax.errorbar(params.values, ypos,
            xerr=[params.values - ci[0].values, ci[1].values - params.values],
            fmt="o", color="#4C72B0", ecolor="#9ab3d9", elinewidth=2.4,
            capsize=4, markersize=7)
for y, (nm, v) in zip(ypos, params.items()):
    sig = "***" if m2.pvalues[nm] < 0.01 else ("**" if m2.pvalues[nm] < 0.05 else
          ("*" if m2.pvalues[nm] < 0.1 else "ns"))
    ax.text(v + (ci[1][nm] - v) + 1.2, y, "%.1f%s" % (v, sig), va="center", fontsize=10)
ax.axvline(0, color="#999999", lw=1, ls="--")
ax.set_yticks(ypos); ax.set_yticklabels([labels.get(k, k) for k in params.index])
ax.set_xlabel("回归系数（95% CI）")
ax.set_title("OLS（含交互项）：平均净效应视角", fontsize=13)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day10_forest.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day10_forest.png")

# ---------------- 5. 图2：交互效应图 vs 组态 XY 图 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=300)
# 左：A×B 交互的回归视角（B 高低分组回归线）
for flag, lab, c in [(True, "B 高", "#C44E52"), (False, "B 低", "#4C72B0")]:
    sub = df[df.B >= df.B.median()] if flag else df[df.B < df.B.median()]
    b, a = np.polyfit(sub.A, sub.Y, 1)
    xs = np.linspace(0, 1, 30)
    axes[0].plot(xs, a + b * xs, color=c, lw=2.2, label="%s（斜率 %.1f）" % (lab, b))
    axes[0].scatter(sub.A, sub.Y, s=12, alpha=0.25, color=c, edgecolors="none")
axes[0].set_title("回归视角：A 的效应随 B 增强（交互项）", fontsize=12)
axes[0].set_xlabel("A 数字化隶属度"); axes[0].set_ylabel("Y 绩效")
axes[0].legend(fontsize=10)
# 右：组态视角 XY 散点（A*B 路径）
Xm = np.minimum(df.A, df.B)
axes[1].scatter(Xm, df.Y, s=18, alpha=0.5, color="#55A868", edgecolors="none")
yyl = np.linspace(0, 100, 50)
axes[1].plot(yyl / 100, yyl, ls="--", color="#999999", lw=1.2)
axes[1].set_title("QCA 视角：min(A,B) 是 Y 的充分条件\n（一致性 %.3f）"
                  % metrics[metrics["组态"] == "A*B"]["一致性"].iloc[0]
                  if "A*B" in metrics["组态"].values else "QCA 视角：组态 XY 图", fontsize=12)
axes[1].set_xlabel("组态隶属度 min(A,B)"); axes[1].set_ylabel("Y 绩效")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("同一批数据的两双眼睛：对称交互 vs 非对称充分", fontsize=13, y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day10_dual.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day10_dual.png")
