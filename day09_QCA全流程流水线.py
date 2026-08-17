# -*- coding: utf-8 -*-
"""
Day 9 ｜ QCA 实操全流程：从原始数据到论文表格
端到端流水线：原始分 → 校准 → 必要性 → 真值表 → 三解 → 指标 → 稳健性 → 图表直出
产出：
  figs/fig_day09_sop.png       全流程 SOP 泳道图
  figs/fig_day09_solution.png  发表级组态解表
  day09_必要性检验.csv / day09_组态解指标.csv / day09_真值表.csv（论文附录表格）
运行：python day09_QCA全流程流水线.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import qca_core as qc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(20260831)

# ================= S0 数据准备 =================
n = 300
conds = ["A", "B", "C", "D", "E"]
raw = {c: np.clip(rng.normal(4, 1.2, n), 1, 7) for c in conds}
m = {c: qc.calibrate(raw[c], 6.2, 4.0, 1.8) for c in conds}
y_lat = np.maximum(np.minimum(m["A"], m["B"]), np.minimum(m["C"], 1 - m["D"]))
y_lat = np.clip(y_lat + rng.normal(0, 0.05, n), 0, 1)
df = pd.DataFrame(raw)
df["Y"] = np.clip(20 + 75 * y_lat, 0, 100)
print("S0 数据准备：%d 案例 × %d 条件" % (n, len(conds)))

# ================= S1 校准（含依据记录） =================
anchors = {"A": (6.2, 4.0, 1.8), "B": (6.2, 4.0, 1.8), "C": (6.2, 4.0, 1.8),
           "D": (6.2, 4.0, 1.8), "E": (6.2, 4.0, 1.8), "Y": (85, 55, 30)}
for c in conds:
    df[c + "_m"] = qc.calibrate(df[c], *anchors[c])
df["Y_m"] = qc.calibrate(df["Y"], *anchors["Y"])
anchor_df = pd.DataFrame(anchors, index=["完全隶属0.95", "交叉点0.5", "完全不隶属0.05"]).T
anchor_df.to_csv(os.path.join(HERE, "day09_校准锚点表.csv"), encoding="utf-8-sig")
print("S1 校准完成，锚点表已导出 day09_校准锚点表.csv")

# ================= S2 必要性分析 =================
mc = [c + "_m" for c in conds]
nec = qc.necessity_table({c: df[c + "_m"] for c in conds}, df["Y_m"])
nec_df = pd.DataFrame(nec, index=["一致性", "覆盖度"]).T
nec_df.to_csv(os.path.join(HERE, "day09_必要性检验.csv"), encoding="utf-8-sig")
print("S2 必要性检验：\n", nec_df.to_string())

# ================= S3 真值表 =================
tt = qc.truth_table(df, mc, "Y_m", n_th=2, cons_th=0.8, crisp=False)
tt.to_csv(os.path.join(HERE, "day09_真值表.csv"), index=False, encoding="utf-8-sig")
print("S3 真值表：%d 行，纳入 %d 行" % (len(tt), tt["include"].sum()))

# ================= S4 三解 =================
sol = qc.three_solutions(tt, mc, directional={c + "_m": d for c, d in
                                              zip(conds, [1, 1, 1, -1, 1])})
for k, v in sol.items():
    print("S4 %s：%s" % (k, " + ".join(v)))

# ================= S5 解指标 =================
metrics, sol_cons, sol_cov = qc.solution_metrics(df, sol["中间解"], mc, "Y_m")
metrics.to_csv(os.path.join(HERE, "day09_组态解指标.csv"), index=False, encoding="utf-8-sig")
print("S5 解指标：\n", metrics.to_string())
print("   解一致性 %.3f，解覆盖度 %.3f" % (sol_cons, sol_cov))

# ================= S6 稳健性快检 =================
cons_obs, p_val = qc.qca_permutation_test(df, sol["中间解"], mc, "Y_m", n_perm=500)
print("S6 置换检验：一致性 %.3f，p = %.4f" % (cons_obs, p_val))

# ================= S7 图表直出 =================
pretty = [s.replace("_m", "") for s in sol["中间解"]]
pretty_pars = [s.replace("_m", "") for s in sol["简约解"]]
metrics_p = metrics.copy(); metrics_p["组态"] = pretty
qc.plot_solution_table(pretty, pretty_pars, conds, metrics_p, sol_cons, sol_cov,
                       os.path.join(FIG, "fig_day09_solution.png"),
                       title="高绩效组态解（全流程流水线输出）")
print("S7 组态解表已输出 fig_day09_solution.png")

# ================= SOP 泳道图 =================
steps = [("S0 数据准备", "案例选择 / 变量测量", "#C3CDE6"),
         ("S1 校准", "三锚点 + 依据记录", "#C3CDE6"),
         ("S2 必要性", "一致性>0.9 且覆盖度>0.5", "#F4E3C7"),
         ("S3 真值表", "频数阈值 + 一致性阈值", "#F4E3C7"),
         ("S4 三解", "复杂 / 简约 / 中间解", "#F4E3C7"),
         ("S5 解指标", "一致性 / 覆盖度 / PRI", "#D7E8D4"),
         ("S6 稳健性", "敏感性扫描 + 置换检验", "#D7E8D4"),
         ("S7 报告", "组态解表 + XY 图 + 案例回嵌", "#D7E8D4")]
fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=300)
ax.axis("off")
for i, (t, sub, c) in enumerate(steps):
    x = 1.1 + (i % 4) * 2.75
    y = 4.6 if i < 4 else 2.4
    ax.add_patch(FancyBboxPatch((x - 1.15, y - 0.55), 2.3, 1.1,
                                boxstyle="round,pad=0.08",
                                facecolor=c, edgecolor="#444444", lw=1.1))
    ax.text(x, y + 0.18, t, ha="center", fontsize=11, weight="bold")
    ax.text(x, y - 0.22, sub, ha="center", fontsize=8.5, color="#555555")
    if i < 3 or (4 <= i < 7):
        ax.annotate("", xy=(x + 1.45, y), xytext=(x + 1.22, y),
                    arrowprops=dict(arrowstyle="->", lw=1.4, color="#555555"))
ax.annotate("", xy=(9.9, 4.0), xytext=(9.9, 3.0),
            arrowprops=dict(arrowstyle="->", lw=1.4, color="#555555",
                            connectionstyle="arc3,rad=0"))
ax.text(5.5, 5.8, "QCA 论文全流程 SOP（八步流水线）", ha="center", fontsize=14, weight="bold")
ax.text(5.5, 1.2, "软件生态对照：fsQCA 软件（图形界面，入门友好）｜R: SetMethods / QCApro（研究级）｜Python: 本系列 qca_core（可嵌入管道）",
        ha="center", fontsize=9, color="#555555")
ax.text(5.5, 0.6, "Stata：适合数据预处理与回归环节；QCA 核心分析建议 R / Python / fsQCA 软件",
        ha="center", fontsize=9, color="#555555")
ax.set_xlim(0, 11); ax.set_ylim(0.2, 6.3)
fig.savefig(os.path.join(FIG, "fig_day09_sop.png"), bbox_inches="tight")
plt.close(fig)
print("[OK] fig_day09_sop.png")

# ================= 投稿自查清单 =================
checklist = [
    "1. 条件选择有理论依据（不是数据里有什么用什么）",
    "2. 校准锚点有记录（理论/分位/外部标准，写入论文附录）",
    "3. 报告了必要性检验（一致性+覆盖度双指标）",
    "4. 真值表随文或附录公开",
    "5. 频数阈值与一致性阈值有理由说明",
    "6. 报告 PRI 一致性，且与一致性差距不大",
    "7. 报告复杂/简约/中间三解，区分核心与边缘条件",
    "8. 报告每条路径的原始覆盖度与唯一覆盖度",
    "9. 做了阈值/锚点敏感性扫描",
    "10. 做了置换检验或其他统计推断",
    "11. 组态解回嵌典型案例解读（呼应 Day 13）",
    "12. 代码与数据可复现（附脚本与种子）",
]
print("\n投稿自查 12 问：")
for c in checklist:
    print(" ", c)
