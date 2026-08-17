# -*- coding: utf-8 -*-
"""
qca_core.py —— QCA 系列推文配套核心库
自实现 QCA 核心算法：模糊集校准、真值表、充分性/必要性分析、
Quine-McCluskey 逻辑最小化（复杂解/简约解/中间解）、NCA 天花板分析。
依赖：numpy / pandas / scipy（可选）
"""
import itertools
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 校准
def calibrate(x, full, cross, non):
    """直接法校准（Ragin 三锚点：完全隶属0.95 / 交叉点0.5 / 完全不隶属0.05）"""
    x = np.asarray(x, float)
    anchors_v = np.array([full, cross, non], float)
    anchors_m = np.array([0.95, 0.50, 0.05])
    logodds = np.log(anchors_m / (1 - anchors_m))
    b, a = np.polyfit(anchors_v, logodds, 1)          # logodds = b*x + a
    ld = b * x + a
    m = np.exp(ld) / (1 + np.exp(ld))
    return np.clip(m, 1e-6, 1 - 1e-6)                  # 避免恰好取到 0 或 1（0.5 需另行处理）

def indirect_calibrate(x, qualitative_scores):
    """间接法：给定研究者质性打分(0~1)对原始变量做保序映射"""
    x = np.asarray(x, float); s = np.asarray(qualitative_scores, float)
    order = np.argsort(x)
    return pd.Series(s[order].argsort().argsort(), index=None).values / max(len(x) - 1, 1)

# ---------------------------------------------------------------- 集合运算
def fuzz_and(*args):
    return np.minimum.reduce(args)

def fuzz_or(*args):
    return np.maximum.reduce(args)

def fuzz_not(x):
    return 1 - np.asarray(x, float)

def consistency_suff(X, Y):
    """充分性一致性：Σmin(X,Y)/ΣX"""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    return float(np.minimum(X, Y).sum() / X.sum())

def coverage_suff(X, Y):
    """充分性覆盖度：Σmin(X,Y)/ΣY"""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    return float(np.minimum(X, Y).sum() / Y.sum())

def pri_consistency(X, Y):
    """PRI 一致性：防止子集同时属于 Y 与 ~Y"""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    num = np.minimum(X, Y).sum() - np.minimum(X, np.minimum(Y, 1 - Y)).sum()
    den = X.sum() - np.minimum(X, 1 - Y).sum()
    return float(num / den) if den > 0 else float("nan")

def necessity_table(conds: dict, Y):
    """必要性检验：返回 {条件: (一致性, 覆盖度)}，一致性>0.9 视为候选必要条件"""
    Y = np.asarray(Y, float); out = {}
    for name, X in conds.items():
        X = np.asarray(X, float)
        cons = float(np.minimum(X, Y).sum() / Y.sum())
        cov = float(np.minimum(X, Y).sum() / X.sum())
        out[name] = (round(cons, 3), round(cov, 3))
    return out

# ---------------------------------------------------------------- 真值表
def truth_table(df, cond_cols, out_col, n_th=1, cons_th=0.8, crisp=True):
    """
    构造真值表。crisp=True 时条件须为0/1；False 时按隶属度>=0.5归入组态，
    行一致性按模糊充分性一致性计算。返回按组态聚合的 DataFrame。
    """
    k = len(cond_cols)
    rows = []
    for bits in itertools.product([0, 1], repeat=k):
        mask = np.ones(len(df), bool)
        Xm = np.ones(len(df))
        for j, b in enumerate(bits):
            x = df[cond_cols[j]].values.astype(float)
            if crisp:
                mask &= (x == b)
            else:
                mask &= ((x >= 0.5) == bool(b))
            Xm = np.minimum(Xm, x if b else 1 - x)
        n = int(mask.sum())
        if n == 0:
            rows.append(list(bits) + [0, np.nan, np.nan, 0]); continue
        Y = df[out_col].values.astype(float)
        if crisp:
            cons = float(Y[mask].mean())
            pri = cons
        else:
            cons = consistency_suff(Xm[mask], Y[mask])
            pri = pri_consistency(Xm[mask], Y[mask])
        inc = int(n >= n_th and cons >= cons_th)
        rows.append(list(bits) + [n, round(cons, 3), round(pri, 3), inc])
    cols = cond_cols + ["n", "consistency", "PRI", "include"]
    return pd.DataFrame(rows, columns=cols)

# ---------------------------------------------------------------- 逻辑最小化
def _combine(a, b):
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    if len(diff) == 1:
        na = list(a); na[diff[0]] = "-"
        return tuple(na)
    return None

def quine_mccluskey(minterms, dontcares=()):
    """QM 算法求素蕴含项。minterms/dontcares 为 0/1 元组列表"""
    prime = set()
    terms = {tuple(str(v) for v in t) for t in
             (set(map(tuple, minterms)) | set(map(tuple, dontcares)))}
    while terms:
        used = set(); new = set()
        tl = list(terms)
        for i in range(len(tl)):
            for j in range(i + 1, len(tl)):
                c = _combine(tl[i], tl[j])
                if c:
                    used.add(tl[i]); used.add(tl[j]); new.add(c)
        prime |= (terms - used)
        terms = new
    if minterms:
        prime = {p for p in prime if any(_covers(p, m) for m in minterms)}
    return sorted(prime)

def _covers(imp, mt):
    return all(i == "-" or i == str(m) for i, m in zip(imp, mt))

def minimize(minterms, dontcares=(), cond_names=None):
    """返回最小覆盖的蕴含项列表（处理素蕴含项图，贪心+回溯保证最小）"""
    minterms = [tuple(str(v) for v in m) for m in minterms]
    primes = quine_mccluskey(minterms, dontcares)
    if not minterms:
        return []
    # 本质蕴含项
    cover_map = {m: [p for p in primes if _covers(p, m)] for m in minterms}
    essential = set()
    for m, ps in cover_map.items():
        if len(ps) == 1:
            essential.add(ps[0])
    covered = {m for m in minterms if any(p in essential for p in cover_map[m])}
    rest = [m for m in minterms if m not in covered]
    rest_primes = [p for p in primes if p not in essential
                   and any(_covers(p, m) for m in rest)]
    best = None
    for r in range(len(rest_primes) + 1):
        for combo in itertools.combinations(rest_primes, r):
            if all(any(_covers(p, m) for p in combo) for m in rest):
                best = list(combo); break
        if best is not None:
            break
    sol = sorted(essential) + (best or [])
    if cond_names:
        return [implicant_str(s, cond_names) for s in sol]
    return sol

def implicant_str(imp, cond_names):
    """蕴含项转字符串：大写=存在，小写/~=缺失，-=无关"""
    parts = []
    for v, n in zip(imp, cond_names):
        if v == "-":
            continue
        parts.append(n if v in (1, "1") else "~" + n)
    return "*".join(parts) if parts else "(常数)"

def three_solutions(tt, cond_cols, directional=None, cons_th=0.8):
    """
    由真值表生成三解。directional: {条件: 1/-1} 理论预期方向（中间解用）。
    返回 dict: complex / parsimonious / intermediate，值为蕴含项表达式列表。
    """
    k = len(cond_cols)
    pos = [tuple(r) for _, r in tt[tt["include"] == 1][cond_cols].astype(int).iterrows()]
    observed = [tuple(r) for _, r in tt[tt["n"] > 0][cond_cols].astype(int).iterrows()]
    allrows = list(itertools.product([0, 1], repeat=k))
    remainder = [r for r in allrows if r not in observed]
    complex_sol = minimize(pos, [], cond_cols)
    pars_sol = minimize(pos, remainder, cond_cols)
    if directional:
        dc = [r for r in remainder if all(
            (r[list(cond_cols).index(c)] == 1) == (d == 1)
            for c, d in directional.items())]
        inter_sol = minimize(pos, dc, cond_cols)
    else:
        inter_sol = complex_sol
    return {"复杂解": complex_sol, "简约解": pars_sol, "中间解": inter_sol}

def solution_metrics(df, sol_strs, cond_cols, out_col):
    """计算每条组态与整体解的一致性/PRI/覆盖度（模糊）"""
    Y = df[out_col].values.astype(float)
    raw_covs, uniq_covs, conss, pris, Xm_all = [], [], [], [], []
    covered = np.zeros(len(df))
    for s in sol_strs:
        Xm = np.ones(len(df))
        for term in s.split("*"):
            neg = term.startswith("~"); name = term.lstrip("~")
            x = df[name].values.astype(float)
            Xm = np.minimum(Xm, 1 - x if neg else x)
        conss.append(consistency_suff(Xm, Y))
        pris.append(pri_consistency(Xm, Y))
        raw = coverage_suff(Xm, Y)
        raw_covs.append(raw)
        Xm_all.append(Xm)
        covered = np.maximum(covered, Xm)
    for i, Xm in enumerate(Xm_all):
        others = np.maximum.reduce([Xm_all[j] for j in range(len(Xm_all)) if j != i]) \
            if len(Xm_all) > 1 else np.zeros(len(df))
        # 唯一覆盖度（近似算法）：仅由本路径覆盖的结果隶属份额。
        # 与标准定义（解覆盖度 − 剔除本路径后的解覆盖度）在清晰集下严格相等，
        # 模糊集下为常用近似，数值上可能与标准定义略有出入。
        uniq_covs.append(float(np.minimum(Xm - np.minimum(Xm, others), Y).clip(0).sum() / Y.sum()))
    sol_cons = consistency_suff(covered, Y)
    sol_cov = coverage_suff(covered, Y)
    return pd.DataFrame({"组态": sol_strs, "一致性": np.round(conss, 3),
                         "PRI": np.round(pris, 3),
                         "原始覆盖度": np.round(raw_covs, 3),
                         "唯一覆盖度": np.round(uniq_covs, 3)}), round(sol_cons, 3), round(sol_cov, 3)

# ---------------------------------------------------------------- NCA
def nca_ceiling(x, y):
    """
    NCA 天花板分析（Dul 2016 近似实现）：
    CE-FH 阶梯包络 + CR 线性天花板（对包络拐点做 OLS）。
    返回 dict(ceiling_line, d_cr, d_cefh, scope)
    """
    x = np.asarray(x, float); y = np.asarray(y, float)
    order = np.argsort(x); xs, ys = x[order], y[order]
    # CE-FH：x 升序下 y 的运行最大值的"左上"包络（取各唯一 x 的最大 y，再做非降修正）
    ux = np.unique(xs)
    ey = np.array([ys[xs == u].max() for u in ux])
    ey = np.maximum.accumulate(ey)
    scope = (ux.max() - ux.min()) * (y.max() - y.min())
    # CE-FH 效应量：天花板（包络）上方空白区面积 / scope
    above = 0.0
    for i in range(len(ux) - 1):
        w = ux[i + 1] - ux[i]
        above += w * max(y.max() - ey[i], 0)
    d_cefh = above / scope if scope > 0 else 0
    # CR：对 (ux, ey) 加权 OLS（权重=每个 ux 处观测数）
    w = np.array([(xs == u).sum() for u in ux], float)
    A = np.vstack([ux, np.ones_like(ux)]).T
    W = np.diag(w)
    beta = np.linalg.solve(A.T @ W @ A, A.T @ W @ ey)
    # CR 效应量：天花板线上方空白区面积 / scope
    ceil_vals = np.clip(beta[0] * ux + beta[1], y.min(), y.max())
    d_cr = float(np.trapezoid(y.max() - ceil_vals, ux)) / scope if scope > 0 else 0
    return {"slope": beta[0], "intercept": beta[1], "ux": ux, "ey": ey,
            "d_cr": round(float(d_cr), 3), "d_cefh": round(float(d_cefh), 3),
            "scope": round(float(scope), 1)}

def nca_bottleneck(x, y, levels=None):
    """瓶颈水平表：达到结果水平 Y=% 所需的最小条件水平 X（基于 CR 天花板反解）"""
    r = nca_ceiling(x, y)
    x = np.asarray(x, float); y = np.asarray(y, float)
    if levels is None:
        levels = np.linspace(10, 100, 10)
    ymin, ymax = y.min(), y.max()
    out = []
    for lv in levels:
        y_req = ymin + (ymax - ymin) * lv / 100
        if abs(r["slope"]) < 1e-9:
            x_req = np.nan
        else:
            x_req = (y_req - r["intercept"]) / r["slope"]
            lo, hi = np.percentile(x, [1, 99])
            x_req = np.clip(x_req, lo, hi)
        out.append((f"{lv:.0f}%", round(float(x_req), 2)))
    return pd.DataFrame(out, columns=["结果水平Y", "条件X最低要求"])

def nca_permutation(x, y, n_perm=200, seed=42):
    """NCA 效应量置换检验 p 值"""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float); y = np.asarray(y, float)
    d_obs = nca_ceiling(x, y)["d_cefh"]
    cnt = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        if nca_ceiling(x, yp)["d_cefh"] >= d_obs:
            cnt += 1
    return d_obs, (cnt + 1) / (n_perm + 1)

# ---------------------------------------------------------------- 稳健性
def role_symbol(term, imp, pars):
    """条件在组态中的角色符号：●核心存在 ⊗核心缺失 ○边缘存在 ⊙边缘缺失 ''无关"""
    hit = [t for t in imp.split("*") if t.lstrip("~") == term]
    if not hit:
        return ""
    present = "~" not in hit[0]
    core = any(any(t.lstrip("~") == term and ("~" in t) == ("~" in hit[0])
                   for t in p.split("*")) for p in pars)
    if present:
        return "●" if core else "○"
    return "⊗" if core else "⊙"

def plot_solution_table(solutions, pars, conds, metrics, sol_cons, sol_cov, path,
                        title="组态解"):
    """绘制发表级组态解表（●⊗○⊙ 符号体系），保存到 path"""
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(2.6 + 1.5 * len(solutions), 0.55 * (len(conds) + 6)), dpi=300)
    ax.axis("off")
    x0, dx = 3.2, 1.5
    rows = len(conds) + 4
    ax.text(x0 - 2.4, rows + 0.6, title, fontsize=13, weight="bold")
    for j in range(len(solutions)):
        ax.text(x0 + j * dx, rows, "解%d" % (j + 1), ha="center", fontsize=11, weight="bold")
    for i, c in enumerate(conds):
        yy = rows - 1 - i
        ax.text(x0 - 2.4, yy, c, fontsize=11)
        for j, s in enumerate(solutions):
            sym = role_symbol(c, s, pars)
            ax.text(x0 + j * dx, yy, sym, ha="center", fontsize=15,
                    fontfamily="DejaVu Sans",
                    color="#1a5fb4" if sym in ("●", "○") else "#b03a2e")
    for j in range(len(solutions)):
        ax.text(x0 + j * dx, 3, "%.3f" % metrics["一致性"][j], ha="center", fontsize=10)
        ax.text(x0 + j * dx, 2, "%.3f" % metrics["PRI"][j], ha="center", fontsize=10)
        ax.text(x0 + j * dx, 1, "%.3f" % metrics["原始覆盖度"][j], ha="center", fontsize=10)
        ax.text(x0 + j * dx, 0, "%.3f" % metrics["唯一覆盖度"][j], ha="center", fontsize=10)
    for i, lab in enumerate(["一致性", "PRI", "原始覆盖度", "唯一覆盖度"]):
        ax.text(x0 - 2.4, 3 - i, lab, fontsize=10, style="italic")
    ax.text(x0 - 2.4, -1.2, "解的一致性：%.3f      解的覆盖度：%.3f" % (sol_cons, sol_cov),
            fontsize=11, weight="bold")
    legend = [("●", "核心存在"), ("⊗", "核心缺失"), ("○", "边缘存在"), ("⊙", "边缘缺失")]
    lx = x0 - 2.4
    for sym, lab in legend:
        ax.text(lx, -2.0, sym, fontsize=10, fontfamily="DejaVu Sans", color="#555555")
        ax.text(lx + 0.28, -2.0, lab, fontsize=9, color="#555555", va="center")
        lx += 1.75
    ax.set_xlim(0, x0 + len(solutions) * dx)
    ax.set_ylim(-2.5, rows + 1)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def qca_permutation_test(df, sol_strs, cond_cols, out_col, n_perm=500, seed=42):
    """Braumoeller(2015) 置换检验：打乱结果变量，看解的一致性是否显著"""
    rng = np.random.default_rng(seed)
    Y = df[out_col].values.astype(float)
    covered = np.zeros(len(df))
    for s in sol_strs:
        Xm = np.ones(len(df))
        for term in s.split("*"):
            neg = term.startswith("~"); x = df[term.lstrip("~")].values.astype(float)
            Xm = np.minimum(Xm, 1 - x if neg else x)
        covered = np.maximum(covered, Xm)
    cons_obs = consistency_suff(covered, Y)
    cnt = 0
    for _ in range(n_perm):
        if consistency_suff(covered, rng.permutation(Y)) >= cons_obs:
            cnt += 1
    return round(cons_obs, 3), round((cnt + 1) / (n_perm + 1), 4)
