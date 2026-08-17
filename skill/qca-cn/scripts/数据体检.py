# -*- coding: utf-8 -*-
"""
数据体检.py —— QCA 组态分析助手 skill 的数据结构探针
用法：
    python 数据体检.py "<数据文件路径>"        # 支持 csv / xlsx / xls / dta
只读数据、不写回。结果直接打印到 stdout。
"""
import sys
import numpy as np
import pandas as pd

def load(path):
    low = path.lower()
    if low.endswith(".csv"):
        for enc in ("utf-8-sig", "gbk"):
            try:
                return pd.read_csv(path, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise SystemExit(">>> csv 编码识别失败（已尝试 utf-8-sig 与 gbk），请先转码")
    if low.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)          # 需要 openpyxl
    if low.endswith(".dta"):
        return pd.read_stata(path)
    raise SystemExit(">>> 不支持的格式（仅 csv/xlsx/xls/dta）")

def main():
    if len(sys.argv) < 2:
        raise SystemExit('用法：python 数据体检.py "<数据文件路径>"')
    path = sys.argv[1]
    df = load(path)
    print(">>> 数据文件: %s" % path)

    print("\n=== 观测数与变量数 ===")
    print("观测数 N = %d，变量数 k = %d" % df.shape)

    print("\n=== 变量清单 ===")
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "缺失数": df.isna().sum(),
        "唯一值个数": df.nunique(dropna=True),
    })
    print(info.to_string())

    num = df.select_dtypes(include=[np.number])
    if num.shape[1] == 0:
        print("\n>>> 无数值变量，无法做 QCA"); return

    print("\n=== 数值变量摘要 ===")
    print(num.describe().loc[["mean", "min", "max"]].round(3).to_string())

    # 二值变量（csQCA 条件/结果候选）
    bin_cols = [c for c in num.columns
                if set(num[c].dropna().unique()) <= {0, 1}]
    print("\n=== 二值变量（取值 ⊆ {0,1}，csQCA 候选） ===")
    print(bin_cols if bin_cols else "（无）")

    # Likert/量表候选（fsQCA 校准前的原始条件）
    likert = [c for c in num.columns
              if 3 <= num[c].nunique(dropna=True) <= 11 and c not in bin_cols]
    print("\n=== Likert/低基数数值变量（3–11 个取值，fsQCA 原始条件候选） ===")
    print(likert if likert else "（无）")

    # 连续变量
    cont = [c for c in num.columns
            if num[c].nunique(dropna=True) > 11]
    print("\n=== 连续变量（>11 个取值） ===")
    print(cont if cont else "（无）")

    # 面板结构检测：寻找一个高基数 id 列 + 一个低基数年份/期数列
    print("\n=== 面板结构检测 ===")
    # id 列必须在行间重复（唯一值个数 < N），且有一定基数
    id_cands = [c for c in df.columns
                if max(10, len(df) // 20) <= df[c].nunique(dropna=True) < len(df)]
    year_cands = [c for c in num.columns
                  if 2 <= num[c].nunique(dropna=True) <= 40
                  and num[c].dropna().between(1900, 2100).all()
                  and (num[c].dropna() == num[c].dropna().astype(int)).all()]
    found = False
    for idc in id_cands:
        for yc in year_cands:
            dup = df.duplicated(subset=[idc, yc]).sum()
            n_id, n_yr = df[idc].nunique(), df[yc].nunique()
            if dup == 0:
                print("面板候选：id 列 = %s（%d 个个体），年份列 = %s（%d 期），"
                      "id×年份 组合无重复，N=%d（%s平衡面板）"
                      % (idc, n_id, yc, n_yr, len(df),
                         "" if len(df) == n_id * n_yr else "非"))
                found = True
    if not found:
        print("未发现典型的 id×年份 面板结构（截面数据或需人工确认）")

    # 低基数变量完整分布
    print("\n=== 低基数变量取值分布（<=12 个取值） ===")
    shown = False
    for c in num.columns:
        nun = num[c].nunique(dropna=True)
        if 1 < nun <= 12:
            print("--- %s ---" % c)
            print(num[c].value_counts(dropna=False).sort_index().to_string())
            shown = True
    if not shown:
        print("（无）")

    print("\n>>> 数据体检完成")

if __name__ == "__main__":
    main()
