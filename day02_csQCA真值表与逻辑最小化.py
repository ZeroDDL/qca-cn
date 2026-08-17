# -*- coding: utf-8 -*-
"""
Day 2 ｜ csQCA：布尔代数、真值表与逻辑最小化
数据：240 个案例 × 5 个二值条件，真实组态 = A*B + C*~D
产出：
  figs/fig_day02_truthtable.png  真值表热力图
  figs/fig_day02_solution.png    组态解表（核心/边缘条件符号）
运行：python day02_csQCA真值表与逻辑最小化.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import qca_core as qc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260824)

# ---------------- 1. 模拟清晰集数据：真实组态 A*B + C*~D ----------------
n = 240
conds = ["A", "B", "C", "D", "E"]          # A技术 B人才 C政策 D管制 E规模
df = pd.DataFrame({c: rng.integers(0, 2, n) for c in conds})
signal = ((df.A & df.B) | (df.C & (1 - df.D))).values.astype(int)
flip = rng.binomial(1, 0.05, n)              # 5% 案例反转（现实噪声/矛盾组态）
df["Y"] = signal ^ flip
df.to_csv(os.path.join(HERE, "day02_data.csv"), index=False, encoding="utf-8-sig")

# ---------------- 2. 真值表 ----------------
tt = qc.truth_table(df, conds, "Y", n_th=2, cons_th=0.8, crisp=True)
tt_obs = tt[tt.n > 0].reset_index(drop=True)
print("真值表（有案例的行）："); print(tt_obs.to_string())

# ---------------- 3. 逻辑最小化与三解 ----------------
dire = {"A": 1, "B": 1, "C": 1, "D": -1, "E": 1}
sol = qc.three_solutions(tt, conds, directional=dire)
for k, v in sol.items():
    print(k, ":", " + ".join(v))
metrics, sol_cons, sol_cov = qc.solution_metrics(df, sol["中间解"], conds, "Y")
print(metrics.to_string()); print("解一致性 %.3f  解覆盖度 %.3f" % (sol_cons, sol_cov))
core_in_pars = set(sol["简约解"])

# ---------------- 4. 图1：真值表热力图 ----------------
fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=300)
mat = tt_obs[conds].values
im = ax.imshow(mat, cmap="Greys", aspect="auto", vmin=0, vmax=1)
for i in range(len(tt_obs)):
    for j, c in enumerate(conds):
        ax.text(j, i, int(mat[i, j]), ha="center", va="center",
                color="white" if mat[i, j] else "#555555", fontsize=10)
    r = tt_obs.iloc[i]
    color = "#1a7a4a" if r["include"] else "#b03a2e"
    ax.text(len(conds) + 0.15, i, "n=%d" % r["n"], va="center", fontsize=9)
    ax.text(len(conds) + 1.35, i, "%.2f" % r["consistency"], va="center",
            fontsize=9, color=color, weight="bold" if r["include"] else "normal")
    ax.text(len(conds) + 2.55, i, "纳入" if r["include"] else "剔除",
            va="center", fontsize=9, color=color)
ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds)
ax.set_xticks([len(conds) + 0.15, len(conds) + 1.35, len(conds) + 2.55], minor=True)
ax.set_xticklabels(["案例数", "一致性", "决策"], minor=True)
ax.tick_params(which="minor", length=0)
ax.set_yticks(range(len(tt_obs)))
ax.set_yticklabels(["组态%d" % (i + 1) for i in range(len(tt_obs))], fontsize=9)
ax.set_title("csQCA 真值表（频数阈值 n≥2，一致性阈值 0.8）", fontsize=13)
ax.set_xlim(-0.5, len(conds) + 3.4)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_day02_truthtable.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day02_truthtable.png")

# ---------------- 5. 图2：组态解表（●核心存在 ⊗核心缺失 ○边缘存在 ⊙边缘缺失） ----------------
solutions = sol["中间解"]
pars = sol["简约解"]

def role(term, imp):
    """条件在蕴含项中的角色：●核心存在 ⊗核心缺失 ○边缘存在 ⊙边缘缺失 ''无关"""
    hit = [t for t in imp.split("*") if t.lstrip("~") == term]
    if not hit:
        return ""
    present = "~" not in hit[0]           # 中间解中：存在还是缺失
    core = any(any(t.lstrip("~") == term and ("~" in t) == ("~" in hit[0])
                   for t in p.split("*")) for p in pars)   # 简约解同向保留→核心
    if present:
        return "●" if core else "○"
    return "⊗" if core else "⊙"

fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
ax.axis("off")
ncol = len(solutions)
x0, dx = 3.2, 1.5
rows = conds + ["一致性", "原始覆盖度", "唯一覆盖度"]
ax.text(x0 - 2.4, len(rows) + 0.4, "组态解（中间解）", fontsize=13, weight="bold")
for j, s in enumerate(solutions):
    ax.text(x0 + j * dx, len(rows), "解%d" % (j + 1), ha="center", fontsize=11, weight="bold")
for i, c in enumerate(conds):
    yy = len(rows) - 1 - i
    ax.text(x0 - 2.4, yy, c, fontsize=11)
    for j, s in enumerate(solutions):
        sym = role(c, s)
        ax.text(x0 + j * dx, yy, sym, ha="center", fontsize=15,
                fontfamily="DejaVu Sans",
                color="#1a5fb4" if sym in ("●", "○") else "#b03a2e")
mrow = metrics
for j in range(ncol):
    ax.text(x0 + j * dx, len(rows) - 1 - len(conds), "%.3f" % mrow["一致性"][j], ha="center", fontsize=10)
    ax.text(x0 + j * dx, len(rows) - 2 - len(conds), "%.3f" % mrow["原始覆盖度"][j], ha="center", fontsize=10)
    ax.text(x0 + j * dx, len(rows) - 3 - len(conds), "%.3f" % mrow["唯一覆盖度"][j], ha="center", fontsize=10)
for i, lab in enumerate(["一致性", "原始覆盖度", "唯一覆盖度"]):
    ax.text(x0 - 2.4, len(rows) - 1 - len(conds) - i, lab, fontsize=10, style="italic")
ax.text(x0 - 2.4, -1.3, "解的一致性：%.3f      解的覆盖度：%.3f" % (sol_cons, sol_cov),
        fontsize=11, weight="bold")
legend = [("●", "核心条件存在"), ("⊗", "核心条件缺失"),
          ("○", "边缘条件存在"), ("⊙", "边缘条件缺失")]
lx = x0 - 2.4
for sym, lab in legend:
    ax.text(lx, -2.1, sym, fontsize=10, fontfamily="DejaVu Sans", color="#555555")
    ax.text(lx + 0.28, -2.1, lab, fontsize=9, color="#555555", va="center")
    lx += 2.35
ax.set_xlim(0, x0 + ncol * dx); ax.set_ylim(-2.6, len(rows) + 1)
fig.savefig(os.path.join(FIG, "fig_day02_solution.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day02_solution.png")
