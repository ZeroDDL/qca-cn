# -*- coding: utf-8 -*-
"""
Day 13 ｜ QCA × 案例研究：用组态解选案例、用过程追踪验机制
数据：复用 Day 10 组态机制（A*B + C*~D），80 企业
产出：
  figs/fig_day13_quadrant.png  案例选择象限图（典型/偏差案例定位）
  figs/fig_day13_tracing.png   过程追踪机制链示意图
  day13_案例清单.csv           各路径的典型/偏差案例
运行：python day13_QCA与案例研究组合.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import qca_core as qc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260904)

# ---------------- 1. 数据与 fsQCA ----------------
n = 80
conds = ["A", "B", "C", "D", "E"]
df = pd.DataFrame({c: np.clip(rng.normal(0.5, 0.22, n), 0.02, 0.98) for c in conds})
y_lat = np.maximum(np.minimum(df.A, df.B), np.minimum(df.C, 1 - df.D))
df["Y"] = np.clip(y_lat + rng.normal(0, 0.05, n), 0, 1)
df["id"] = ["Case%02d" % i for i in range(n)]
tt = qc.truth_table(df, conds, "Y", n_th=2, cons_th=0.8, crisp=False)
sol = qc.three_solutions(tt, conds, directional={"A": 1, "B": 1, "C": 1, "D": -1, "E": 1})
paths = sol["中间解"]
metrics, sol_cons, sol_cov = qc.solution_metrics(df, paths, conds, "Y")
print("组态解：", paths, "解一致性 %.3f" % sol_cons)

def config_membership(frame, s):
    Xm = np.ones(len(frame))
    for term in s.split("*"):
        neg = term.startswith("~")
        x = frame[term.lstrip("~")].values.astype(float)
        Xm = np.minimum(Xm, 1 - x if neg else x)
    return Xm

# ---------------- 2. 案例选择：典型 vs 偏差 ----------------
records = []
for p in paths:
    Xm = config_membership(df, p)
    for i in range(n):
        records.append({"path": p, "id": df.id[i], "Xm": Xm[i], "Y": df.Y[i]})
cs = pd.DataFrame(records)
cs["类型"] = np.where((cs.Xm > 0.5) & (cs.Y > 0.5), "典型案例",
             np.where((cs.Xm > 0.5) & (cs.Y <= 0.5), "偏差案例",
             np.where((cs.Xm <= 0.5) & (cs.Y > 0.5), "路径外成功", "普通案例")))
pick = cs[cs["类型"].isin(["典型案例", "偏差案例"])].sort_values(
    ["path", "类型", "Xm"], ascending=[True, True, False])
pick.to_csv(os.path.join(HERE, "day13_案例清单.csv"), index=False, encoding="utf-8-sig")
for p in paths:
    sub = cs[cs.path == p]
    typ = sub[(sub["类型"] == "典型案例")].nlargest(2, "Xm")
    dev = sub[(sub["类型"] == "偏差案例")].nlargest(2, "Xm")
    print("路径 %s：典型案例 %s；偏差案例 %s"
          % (p, ", ".join(typ.id), ", ".join(dev.id) if len(dev) else "无"))

# ---------------- 3. 图1：案例选择象限图（以路径1为例） ----------------
p0 = paths[0]
Xm = config_membership(df, p0)
fig, ax = plt.subplots(figsize=(9.4, 5.6), dpi=300)
sub = cs[cs.path == p0]
for typ, c, mk in [("典型案例", "#1a7a4a", "o"), ("偏差案例", "#C44E52", "X"),
                   ("路径外成功", "#DD8452", "s"), ("普通案例", "#aaaaaa", ".")]:
    d = sub[sub["类型"] == typ]
    ax.scatter(d.Xm, d.Y, s=46, alpha=0.8, color=c, marker=mk, label=typ, edgecolors="none")
# 标注最值得研究的案例
top_typ = sub[sub["类型"] == "典型案例"].nlargest(3, "Xm")
top_dev = sub[sub["类型"] == "偏差案例"].nlargest(2, "Xm")
for _, r in top_typ.iterrows():
    ax.annotate(r["id"], (r.Xm, r.Y), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
for _, r in top_dev.iterrows():
    ax.annotate(r["id"], (r.Xm, r.Y), textcoords="offset points", xytext=(6, -10),
                fontsize=8.5, color="#C44E52", weight="bold")
ax.axvline(0.5, ls="--", color="#999999"); ax.axhline(0.5, ls="--", color="#999999")
ax.text(0.97, 0.97, "典型案例区\n（深挖机制）", ha="right", fontsize=10, color="#1a7a4a")
ax.text(0.97, 0.06, "偏差案例区\n（找遗漏条件）", ha="right", fontsize=10, color="#C44E52")
ax.set_xlabel("组态隶属度（路径：%s）" % p0.replace("*", "×").replace("~", "非"))
ax.set_ylabel("结果隶属度 Y")
ax.set_title("案例选择象限图：选案例不是选最成功的，而是选最有信息量的", fontsize=12)
ax.legend(fontsize=9, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day13_quadrant.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day13_quadrant.png")

# ---------------- 4. 图2：过程追踪机制链示意 ----------------
fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=300)
ax.axis("off")
chain = [("组态条件\nA×B 同时具备", "#C3CDE6"),
         ("中介机制\n资源互补效应", "#F4E3C7"),
         ("可观测证据\n研发周期缩短", "#D7E8D4"),
         ("结果\n高绩效", "#DD8452")]
for i, (t, c) in enumerate(chain):
    x = 1.1 + i * 2.75
    ax.add_patch(FancyBboxPatch((x - 1.05, 1.6), 2.1, 1.1, boxstyle="round,pad=0.08",
                                facecolor=c, edgecolor="#444444", lw=1.1))
    ax.text(x, 2.15, t, ha="center", va="center", fontsize=10)
    if i < 3:
        ax.add_patch(FancyArrowPatch((x + 1.15, 2.15), (x + 2.75 - 1.15, 2.15),
                                     arrowstyle="->", lw=1.6, color="#555555"))
ax.text(5.4, 3.6, "过程追踪：在典型案例内部验证「组态 → 机制 → 结果」的因果链",
        ha="center", fontsize=13, weight="bold")
ax.text(5.4, 0.9, "贝叶斯直觉：每找到一条机制证据，对组态因果解释的信心就更新一次；\n偏差案例则提示被遗漏的条件或竞争性机制",
        ha="center", fontsize=10, color="#555555")
ax.set_xlim(0, 11); ax.set_ylim(0.4, 4.1)
fig.savefig(os.path.join(FIG, "fig_day13_tracing.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day13_tracing.png")
