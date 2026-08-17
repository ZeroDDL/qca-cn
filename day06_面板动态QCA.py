# -*- coding: utf-8 -*-
"""
Day 6 ｜ 动态/面板 QCA：组态会随时间漂移吗？
数据：50 省份 × 6 年面板，真实组态 A*B + C*~D，其中 C*~D 路径的充分性随时间衰减
产出：
  figs/fig_day06_becons.png   组间（逐年）一致性折线
  figs/fig_day06_heatmap.png  组态主导路径热力图（省份×年份）
  figs/fig_day06_solution.png 汇总（pooled）组态解表
运行：python day06_面板动态QCA.py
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
rng = np.random.default_rng(20260828)

# ---------------- 1. 模拟面板数据（2022 年路径2 发生结构性衰减） ----------------
N, T = 50, 6
years = list(range(2019, 2019 + T))
conds = ["A", "B", "C", "D", "E"]
rows = []
for i in range(N):
    base = {c: np.clip(rng.normal(0.5, 0.22), 0.05, 0.95) for c in conds}
    for t, yr in enumerate(years):
        rec = {"id": "P%02d" % i, "year": yr}
        for c in conds:                     # 省份特质 + 年度扰动
            rec[c] = np.clip(0.6 * base[c] + 0.4 * rng.normal(0.5, 0.22), 0.02, 0.98)
        path1 = np.minimum(rec["A"], rec["B"])
        path2 = np.minimum(rec["C"], 1 - rec["D"])
        active = 1.0 if yr <= 2021 else 0.05        # 路径2 在 2022 年后失效
        y = np.clip(np.maximum(path1, path2 * active) + rng.normal(0, 0.04), 0, 1)
        rec["Y"] = y
        rows.append(rec)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "day06_data.csv"), index=False, encoding="utf-8-sig")

# ---------------- 2. 汇总 QCA（pooled）----------------
tt = qc.truth_table(df, conds, "Y", n_th=2, cons_th=0.8, crisp=False)
sol = qc.three_solutions(tt, conds, directional={"A": 1, "B": 1, "C": 1, "D": -1, "E": 1})
paths = sol["中间解"]
metrics, sol_cons, sol_cov = qc.solution_metrics(df, paths, conds, "Y")
print("汇总解：", paths)
print(metrics.to_string()); print("汇总一致性 %.3f 覆盖度 %.3f" % (sol_cons, sol_cov))

def config_membership(frame, s):
    Xm = np.ones(len(frame))
    for term in s.split("*"):
        neg = term.startswith("~")
        x = frame[term.lstrip("~")].values.astype(float)
        Xm = np.minimum(Xm, 1 - x if neg else x)
    return Xm

# ---------------- 3. 三类一致性（Garcia-Castro & Ariño 2016）----------------
# 对两条「理论路径」A*B 与 C*~D 计算逐年组间一致性（becons）
canon = ["A*B", "C*~D"]
print("\n理论路径的组间一致性（becons，逐年）：")
becons = {}
for p in canon:
    becons[p] = []
    for yr in years:
        sub = df[df.year == yr]
        Xm = config_membership(sub, p)
        becons[p].append(qc.consistency_suff(Xm, sub["Y"].values))
        print("  %-5s %d: %.3f" % (p, yr, becons[p][-1]))
# 组内一致性（wicons）示例：逐案例
wicons = {}
for pid in sorted(df.id.unique()):
    sub = df[df.id == pid]
    wicons[pid] = qc.consistency_suff(config_membership(sub, "A*B"), sub["Y"].values)
wv = np.array(list(wicons.values()))
print("路径 A*B 的组内一致性 wicons：均值 %.3f，区间 [%.3f, %.3f]"
      % (wv.mean(), wv.min(), wv.max()))

# ---------------- 4. 图1：becons 逐年折线 ----------------
fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=300)
colors = ["#4C72B0", "#C44E52", "#55A868"]
for j, p in enumerate(canon):
    ax.plot(years, becons[p], marker="o", lw=2, color=colors[j % 3],
            label="理论路径：%s" % p.replace("*", "×").replace("~", "非"))
ax.axhline(0.8, ls="--", color="#999999", lw=1.2)
ax.text(years[0] + 0.05, 0.805, "充分性阈值 0.8", fontsize=9, color="#777777")
ax.set_xlabel("年份"); ax.set_ylabel("组间一致性（becons）")
ax.set_title("动态 QCA：路径2 的一致性随时间衰减并逼近阈值", fontsize=13)
ax.set_xticks(years); ax.set_ylim(0.5, 1.0)
ax.legend(fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day06_becons.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day06_becons.png")

# ---------------- 5. 图2：组态主导路径热力图（省份×年份） ----------------
dom = np.zeros((N, T))
ids = sorted(df.id.unique())
for i, pid in enumerate(ids):
    for t, yr in enumerate(years):
        sub = df[(df.id == pid) & (df.year == yr)]
        ms = [config_membership(sub, p)[0] for p in canon]
        dom[i, t] = np.argmax(ms) + 1 if max(ms) > 0.5 else 0
fig, ax = plt.subplots(figsize=(9.6, 6.4), dpi=300)
cmap = plt.matplotlib.colors.ListedColormap(["#f0f0f0", "#4C72B0", "#C44E52"])
ax.imshow(dom, aspect="auto", cmap=cmap, vmin=0, vmax=len(canon))
ax.set_xticks(range(T)); ax.set_xticklabels(years)
ax.set_yticks(range(N)); ax.set_yticklabels(ids, fontsize=7)
ax.set_title("各省份各年份的「主导路径」（灰=无路径隶属度过半）", fontsize=12)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
           ["#f0f0f0", "#4C72B0", "#C44E52"]]
labs = ["无明显路径"] + ["主导路径：%s" % p.replace("*", "×").replace("~", "非")
                     for p in canon]
ax.legend(handles, labs, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day06_heatmap.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day06_heatmap.png")

# ---------------- 6. 图3：汇总组态解表 ----------------
qc.plot_solution_table(paths, sol["简约解"], conds, metrics, sol_cons, sol_cov,
                       os.path.join(FIG, "fig_day06_solution.png"),
                       title="面板数据汇总（pooled）组态解")
print("[OK] fig_day06_solution.png")
