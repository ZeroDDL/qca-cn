# -*- coding: utf-8 -*-
"""
Day 7 ｜ 时间序列 QCA（TQCA）：事件顺序也是因果条件
数据：80 个地区的政策事件编年（A 放权改革 / B 开放试点 / C 财政补贴 / D 数字基建）
真实机制：先放权后开放（A→B）且配套补贴（C）→ 高增长
对比：仅用"事件有无"的静态 QCA vs 加入"顺序条件"的 TQCA
产出：
  figs/fig_day07_swimlane.png  事件编年泳道图
  figs/fig_day07_compare.png   静态解 vs TQCA 解的一致性/覆盖度对比
运行：python day07_时间序列QCA.py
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
rng = np.random.default_rng(20260829)

# ---------------- 1. 模拟事件编年 ----------------
n = 80
recs = []
for i in range(n):
    A = rng.random() < 0.75      # 发生放权改革
    B = rng.random() < 0.75      # 发生开放试点
    C = rng.random() < 0.6       # 有财政补贴
    D = rng.random() < 0.5       # 有数字基建
    # 若 A、B 都发生，随机决定先后
    AB_seq = int(A and B and rng.random() < 0.5)   # A 先于 B
    BA_seq = int(A and B and not AB_seq)           # B 先于 A
    # 事件时间（供泳道图）
    tA = rng.uniform(0, 6) if A else np.nan
    tB = (tA + rng.uniform(0.5, 2.5)) if (A and B and AB_seq) else \
         (rng.uniform(0, 6) if B else np.nan)
    if A and B and BA_seq:
        tA = tB + rng.uniform(0.5, 2.5)
    tC = rng.uniform(0, 8) if C else np.nan
    tD = rng.uniform(0, 8) if D else np.nan
    # 真实机制：A→B 顺序 + C 配套 → 高增长（少量矛盾案例）
    success = (AB_seq and C)
    Y = int(success) if rng.random() > 0.08 else int(not success)
    recs.append(dict(id="R%02d" % i, A=int(A), B=int(B), C=int(C), D=int(D),
                     AB_seq=AB_seq, BA_seq=BA_seq, Y=Y, tA=tA, tB=tB, tC=tC, tD=tD))
df = pd.DataFrame(recs)
df.to_csv(os.path.join(HERE, "day07_data.csv"), index=False, encoding="utf-8-sig")

# ---------------- 2. 静态 QCA（只用"事件有无"）----------------
tt_s = qc.truth_table(df, ["A", "B", "C", "D"], "Y", n_th=2, cons_th=0.8, crisp=True)
sol_s = qc.three_solutions(tt_s, ["A", "B", "C", "D"])
m_s, cons_s, cov_s = qc.solution_metrics(df, sol_s["复杂解"], ["A", "B", "C", "D"], "Y") \
    if sol_s["复杂解"] else (None, np.nan, np.nan)
print("静态 QCA 复杂解：", sol_s["复杂解"], "一致性 %.3f 覆盖度 %.3f" % (cons_s, cov_s))

# ---------------- 3. TQCA（加入顺序条件）----------------
tconds = ["A", "B", "C", "D", "AB_seq", "BA_seq"]
tt_t = qc.truth_table(df, tconds, "Y", n_th=2, cons_th=0.8, crisp=True)
sol_t = qc.three_solutions(tt_t, tconds)
print("TQCA 简约解：", sol_t["简约解"])
m_t, cons_t, cov_t = qc.solution_metrics(df, sol_t["复杂解"], tconds, "Y")
print("TQCA 复杂解：", sol_t["复杂解"], "一致性 %.3f 覆盖度 %.3f" % (cons_t, cov_t))
print(m_t.to_string())

# ---------------- 4. 图1：事件编年泳道图（前 14 个案例） ----------------
fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)
sub = df.head(14).iloc[::-1]
ev = [("tA", "A 放权改革", "#4C72B0", "o"), ("tB", "B 开放试点", "#C44E52", "s"),
      ("tC", "C 财政补贴", "#55A868", "^"), ("tD", "D 数字基建", "#8172B2", "D")]
for i, (_, r) in enumerate(sub.iterrows()):
    ax.axhline(i, color="#eeeeee", lw=1, zorder=1)
    for col, lab, c, mk in ev:
        if not np.isnan(r[col]):
            ax.scatter(r[col], i, marker=mk, s=70, color=c, zorder=3,
                       edgecolors="white", label=lab if i == 0 else None)
    ax.text(10.6, i, "高增长" if r["Y"] else "低增长", va="center", fontsize=9,
            color="#1a7a4a" if r["Y"] else "#999999", weight="bold" if r["Y"] else "normal")
    ax.text(-1.1, i, r["id"], va="center", fontsize=9)
ax.set_yticks([])
ax.set_xlim(-1.5, 12); ax.set_xlabel("事件发生的相对时间")
ax.set_title("政策事件编年泳道图：同样的政策包，顺序不同、结局不同", fontsize=13)
ax.legend(loc="upper right", fontsize=9, ncol=2)
ax.spines[["top", "right", "left"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day07_swimlane.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day07_swimlane.png")

# ---------------- 5. 图2：静态 vs TQCA 解质量对比 ----------------
fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=300)
x = np.arange(2); w = 0.34
cons_vals = [0 if np.isnan(cons_s) else cons_s, cons_t]
cov_vals = [0 if np.isnan(cov_s) else cov_s, cov_t]
b1 = ax.bar(x - w / 2, cons_vals, w, label="解的一致性", color="#4C72B0")
b2 = ax.bar(x + w / 2, cov_vals, w, label="解的覆盖度", color="#DD8452")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                "%.2f" % b.get_height(), ha="center", fontsize=10)
ax.text(0, 0.06, "无解：\n无组态通过 0.8 阈值", ha="center", fontsize=10, color="#b03a2e")
ax.axhline(0.8, ls="--", color="#999999", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(["静态 QCA\n（仅事件有无：A/B/C/D）",
                    "TQCA\n（加入顺序条件：AB_seq/BA_seq）"], fontsize=10)
ax.set_ylim(0, 1.12); ax.set_ylabel("指标值")
ax.set_title("引入事件顺序后，解的一致性显著提升", fontsize=13)
ax.legend(fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day07_compare.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day07_compare.png")
