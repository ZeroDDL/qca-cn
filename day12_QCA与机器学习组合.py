# -*- coding: utf-8 -*-
"""
Day 12 ｜ QCA × 机器学习：XGBoost+SHAP 选条件，fsQCA 讲路径
数据：500 企业 × 20 个候选条件，真实机制只用 A/B/C/D（A*B + C*~D），其余为噪声
流程：XGBoost 拟合 → SHAP 特征筛选（Top5）→ fsQCA 组态 → SHAP 交互值对照
产出：
  figs/fig_day12_shap.png     SHAP 特征重要性条形图 + 蜂群图
  figs/fig_day12_interact.png SHAP 交互值热力图（Top6 条件）
  figs/fig_day12_solution.png 筛选后 fsQCA 组态解表
运行：python day12_QCA与机器学习组合.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import qca_core as qc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260903)

# ---------------- 1. 数据：20 个候选条件，只有 4 个真相关 ----------------
n = 500
cols = ["A", "B", "C", "D"] + ["N%02d" % i for i in range(1, 17)]
df = pd.DataFrame({c: rng.random(n) for c in cols})
y_lat = np.maximum(np.minimum(df.A, df.B), np.minimum(df.C, 1 - df.D))
df["Y"] = np.clip(y_lat + rng.normal(0, 0.05, n), 0, 1)
df.to_csv(os.path.join(HERE, "day12_data.csv"), index=False, encoding="utf-8-sig")

# ---------------- 2. XGBoost + SHAP ----------------
X = df[cols]; Y = df["Y"]
model = xgb.XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.08,
                         subsample=0.9, random_state=42)
model.fit(X, Y)
r2 = model.score(X, Y)
print("XGBoost 拟合 R2 = %.3f" % r2)

dm = xgb.DMatrix(X, label=Y)
sv = model.get_booster().predict(dm, pred_contribs=True)[:, :-1]   # 最后一列是 bias
imp = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
print("SHAP 重要性 Top8："); print(imp.head(8).round(4).to_string())
top = imp.head(5).index.tolist()
print("SHAP 筛选 Top5 条件：", top)

# ---------------- 3. SHAP 交互值（Top6 条件） ----------------
top6 = imp.head(6).index.tolist()
inter_full = model.get_booster().predict(dm, pred_interactions=True)[:, :-1, :-1]
idx = [cols.index(c) for c in top6]
mean_inter = np.abs(inter_full).mean(axis=0)[np.ix_(idx, idx)]
print("SHAP 交互值矩阵（Top6）：")
print(pd.DataFrame(mean_inter, index=top6, columns=top6).round(4).to_string())

# ---------------- 4. fsQCA（仅用 SHAP 筛出的 Top5） ----------------
tt = qc.truth_table(df, top, "Y", n_th=3, cons_th=0.8, crisp=False)
dire = {c: (-1 if c == "D" else 1) for c in top}
sol = qc.three_solutions(tt, top, directional=dire)
metrics, sol_cons, sol_cov = qc.solution_metrics(df, sol["中间解"], top, "Y")
print("fsQCA（Top5 条件）中间解：", sol["中间解"])
print(metrics.to_string()); print("解一致性 %.3f 覆盖度 %.3f" % (sol_cons, sol_cov))

# ---------------- 5. 图1：SHAP 重要性 + 蜂群 ----------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=300)
top10 = imp.head(10).iloc[::-1]
colors = ["#C44E52" if i in ["A", "B", "C", "D"] else "#C3CDE6" for i in top10.index]
axes[0].barh(range(10), top10.values, color=colors)
axes[0].set_yticks(range(10)); axes[0].set_yticklabels(top10.index)
axes[0].set_xlabel("平均 |SHAP 值|")
axes[0].set_title("SHAP 特征重要性（红=真实条件）", fontsize=12)
# 蜂群图（Top8）
top8 = imp.head(8).index.tolist()
sv_df = pd.DataFrame(sv, columns=cols)
for j, c in enumerate(top8[::-1]):
    vals = sv_df[c]
    sc = axes[1].scatter(vals, np.full(n, j) + rng.normal(0, 0.12, n),
                         c=X[c], cmap="coolwarm", s=6, alpha=0.6, edgecolors="none")
axes[1].set_yticks(range(8)); axes[1].set_yticklabels(top8[::-1])
axes[1].set_xlabel("SHAP 值（对 Y 的贡献）")
axes[1].set_title("SHAP 蜂群图（颜色=条件取值高低）", fontsize=12)
fig.colorbar(sc, ax=axes[1], label="条件取值", shrink=0.8)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day12_shap.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day12_shap.png")

# ---------------- 6. 图2：SHAP 交互值热力图 ----------------
fig, ax = plt.subplots(figsize=(7.6, 6.0), dpi=300)
im = ax.imshow(mean_inter, cmap="Reds")
ax.set_xticks(range(6)); ax.set_xticklabels(top6)
ax.set_yticks(range(6)); ax.set_yticklabels(top6)
for i in range(6):
    for j in range(6):
        ax.text(j, i, "%.3f" % mean_inter[i, j], ha="center", va="center", fontsize=9,
                color="white" if mean_inter[i, j] > mean_inter.max() * 0.5 else "#555555")
ax.set_title("SHAP 交互值热力图：A×B、C×D 交互最强\n（与 fsQCA 组态 A*B、C*~D 互相印证）", fontsize=12)
fig.colorbar(im, shrink=0.8, label="平均 |SHAP 交互值|")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day12_interact.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day12_interact.png")

# ---------------- 7. 图3：组态解表 ----------------
qc.plot_solution_table(sol["中间解"], sol["简约解"], top, metrics, sol_cons, sol_cov,
                       os.path.join(FIG, "fig_day12_solution.png"),
                       title="ML 筛选后 fsQCA 组态解（Top5 条件）")
print("[OK] fig_day12_solution.png")
