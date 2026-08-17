# -*- coding: utf-8 -*-
"""
Day 3 ｜ fsQCA：模糊集校准与充分性分析
数据：300 个企业 × 5 个 Likert 连续条件，真实组态 = A*B + C*~D（模糊）
产出：
  figs/fig_day03_calibration.png   校准 S 曲线与锚点
  figs/fig_day03_necessity.png     必要条件气泡图
  figs/fig_day03_xy.png            组态充分性 XY 散点图
  figs/fig_day03_solution.png      组态解表
运行：python day03_fsQCA校准与充分性分析.py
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
rng = np.random.default_rng(20260825)

# ---------------- 1. 模拟 Likert 连续数据（1~7 量表合成分） ----------------
n = 300
conds = ["A", "B", "C", "D", "E"]   # A数字化 B人才 C政策 D管制 E规模
raw = {c: np.clip(rng.normal(4, 1.2, n), 1, 7) for c in conds}
m = {c: qc.calibrate(raw[c], full=6.2, cross=4.0, non=1.8) for c in conds}
# 真实组态：min(A,B) 或 min(C,1-D) 驱动 Y（模糊 AND/OR）
y_lat = np.maximum(np.minimum(m["A"], m["B"]), np.minimum(m["C"], 1 - m["D"]))
y_lat = np.clip(y_lat + rng.normal(0, 0.05, n), 0, 1)
raw["Y"] = np.clip(20 + 75 * y_lat, 0, 100)          # 绩效指数 0~100
df = pd.DataFrame(raw)
df.to_csv(os.path.join(HERE, "day03_data.csv"), index=False, encoding="utf-8-sig")

# ---------------- 2. 直接法校准 ----------------
for c in conds:
    df[c + "_m"] = m[c]
df["Y_m"] = qc.calibrate(df["Y"], full=85, cross=55, non=30)
mc = [c + "_m" for c in conds]

# 图1：校准曲线（以条件 A 为例）
fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=300)
xs = np.linspace(1, 7, 300)
ax.plot(xs, qc.calibrate(xs, 6.2, 4.0, 1.8), color="#4C72B0", lw=2.2, label="校准 S 曲线")
ax.scatter(df["A"], df["A_m"] + rng.normal(0, 0.012, n), s=16, alpha=0.55,
           color="#55A868", edgecolors="none", label="案例隶属度")
for v, lab, c in [(6.2, "完全隶属 0.95", "#1a7a4a"), (4.0, "交叉点 0.5", "#b8860b"),
                  (1.8, "完全不隶属 0.05", "#b03a2e")]:
    ax.axvline(v, ls="--", lw=1, color=c)
    ax.text(v + 0.05, 0.06 if v != 4.0 else 0.55, lab, fontsize=10, color=c)
ax.set_xlabel("原始得分（数字化投入强度，1–7 量表）")
ax.set_ylabel("集合隶属度")
ax.set_title("直接法校准：三锚点决定「多高算高」", fontsize=13)
ax.legend(loc="upper left", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day03_calibration.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day03_calibration.png")

# ---------------- 3. 必要性分析 + 气泡图 ----------------
nec = qc.necessity_table({c: df[c + "_m"] for c in conds}, df["Y_m"])
print("必要性检验（一致性, 覆盖度）：", nec)
fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
for i, (c, (cons, cov)) in enumerate(nec.items()):
    size = 120 + 900 * cons
    color = "#b03a2e" if cons >= 0.9 else "#4C72B0"
    ax.scatter(cov, cons, s=size, alpha=0.65, color=color, edgecolors="white")
    ax.annotate(c, (cov, cons), ha="center", va="center", fontsize=11, weight="bold")
ax.axhline(0.9, ls="--", color="#b03a2e", lw=1.2)
ax.text(0.42, 0.905, "必要条件阈值（一致性 = 0.9）", fontsize=10, color="#b03a2e")
ax.set_xlabel("必要性覆盖度"); ax.set_ylabel("必要性一致性")
ax.set_title("必要条件气泡图：越靠上越「必要」，气泡越大一致性越高", fontsize=13)
ax.set_xlim(0.4, 1.0); ax.set_ylim(0.5, 1.02)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day03_necessity.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day03_necessity.png")

# ---------------- 4. 真值表 + 三解 ----------------
tt = qc.truth_table(df, mc, "Y_m", n_th=2, cons_th=0.8, crisp=False)
sol = qc.three_solutions(tt, mc, directional={c + "_m": d for c, d in
                                              zip(conds, [1, 1, 1, -1, 1])})
print("中间解：", sol["中间解"])
metrics, sol_cons, sol_cov = qc.solution_metrics(df, sol["中间解"], mc, "Y_m")
metrics["组态"] = [s.replace("_m", "") for s in metrics["组态"]]
print(metrics.to_string()); print("解一致性 %.3f  解覆盖度 %.3f" % (sol_cons, sol_cov))
pretty = [s.replace("_m", "") for s in sol["中间解"]]
pretty_pars = [s.replace("_m", "") for s in sol["简约解"]]

# ---------------- 5. 组态解表 ----------------
qc.plot_solution_table(pretty, pretty_pars, conds, metrics, sol_cons, sol_cov,
                       os.path.join(FIG, "fig_day03_solution.png"),
                       title="高绩效组态解（fsQCA 中间解）")
print("[OK] fig_day03_solution.png")

# ---------------- 6. XY 充分性散点图（每条路径一张） ----------------
k = len(sol["中间解"])
fig, axes = plt.subplots(1, k, figsize=(5.2 * k, 5.0), dpi=300)
if k == 1:
    axes = [axes]
for j, s in enumerate(sol["中间解"]):
    Xm = np.ones(n)
    for term in s.split("*"):
        neg = term.startswith("~"); x = df[term.lstrip("~")].values
        Xm = np.minimum(Xm, 1 - x if neg else x)
    ax = axes[j]
    ax.scatter(Xm, df["Y_m"], s=22, alpha=0.6, color="#4C72B0", edgecolors="none")
    ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1.2)
    ax.fill_between([0, 1], [0, 1], 1, alpha=0.08, color="#55A868")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    lab = s.replace("_m", "").replace("*", " × ").replace("~", "非")
    ax.set_title("路径%d：%s\n一致性=%.3f 覆盖度=%.3f"
                 % (j + 1, lab, metrics["一致性"][j], metrics["原始覆盖度"][j]), fontsize=11)
    ax.set_xlabel("组态隶属度 X"); ax.set_ylabel("结果隶属度 Y")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("充分性 XY 图：点越贴近左上三角，组态越充分", fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day03_xy.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day03_xy.png")
