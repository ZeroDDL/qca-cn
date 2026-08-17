# QCA 方法全谱系（qca-cn）

「QCA 方法全谱系」14 天系列推文的全部配套代码与模拟数据。所有脚本固定随机种子，**一键运行即可复现推文中的全部结果与图表**。

内容覆盖：csQCA / fsQCA / mvQCA 三大经典变体、必要条件分析（NCA）、面板动态 QCA、时间序列 QCA、稳健性与统计推断（置换检验、贝叶斯后验），以及 QCA × 回归 / PLS-SEM / 机器学习 / 案例研究四种组合打法，最后一天以论文写作模板收官。

## 环境依赖

```bash
pip install numpy pandas matplotlib scipy statsmodels xgboost
```

- Python ≥ 3.10（开发与验证环境：Python 3.11）
- `xgboost` 仅 day12（QCA×机器学习）需要，其余脚本不依赖
- 图表中文字体：Windows 自带微软雅黑/黑体即可；Mac 用户请将脚本头部 `font.sans-serif` 改为 `["PingFang SC", "Heiti SC"]`

## 文件索引

| 文件 | 对应推文 | 内容 |
| --- | --- | --- |
| `qca_core.py` | 全系列共用 | 核心算法库：直接法校准、真值表、Quine-McCluskey 最小化（三解）、一致性/PRI/覆盖度、NCA 天花板与瓶颈表、置换检验、发表级组态解表绘制 |
| `day01_组态思维总览.py` | Day 1 | 对称 vs 非对称关系对比图、QCA 家族谱系图 |
| `day02_csQCA真值表与逻辑最小化.py` | Day 2 | 清晰集真值表、QM 最小化、三解、组态解表 |
| `day03_fsQCA校准与充分性分析.py` | Day 3 | 模糊集校准 S 曲线、必要性气泡图、XY 充分性散点 |
| `day04_mvQCA与变体选型.py` | Day 4 | cs/fs/mv 三变体对比实验、选型决策树 |
| `day05_必要条件分析NCA.py` | Day 5 | NCA 天花板（CR/CE-FH）、瓶颈水平表、置换检验 |
| `day06_面板动态QCA.py` | Day 6 | becons/wicons/pocons 分解、组态漂移诊断 |
| `day07_时间序列QCA.py` | Day 7 | TQCA 事件顺序编码、静态 vs 时序解对比 |
| `day08_稳健性与贝叶斯规则集.py` | Day 8 | 阈值/锚点敏感性扫描、置换检验、Beta 后验 |
| `day09_QCA全流程流水线.py` | Day 9 | 八步 SOP 端到端流水线，自动导出论文附录 CSV |
| `day10_QCA与回归组合.py` | Day 10 | OLS（含交互项）× fsQCA 对照分析 |
| `day11_QCA与SEM组合.py` | Day 11 | 路径回归 + NCA + fsQCA 三角互证 |
| `day12_QCA与机器学习组合.py` | Day 12 | XGBoost+SHAP 特征筛选（`pred_contribs`）→ fsQCA |
| `day13_QCA与案例研究组合.py` | Day 13 | 典型/偏差案例象限定位、案例清单自动生成 |
| `day14_收官知识地图.py` | Day 14 | 14 天知识地图、组合拳适用性雷达图 |

## 使用方法

```bash
python day03_fsQCA校准与充分性分析.py   # 任选一天运行
```

- 输出图表保存在 `figs/`（300 dpi，公众号/论文直出，仓库已附生成好的全部图表）；
- 模拟数据保存为 `dayXX_data.csv`（utf-8-sig 编码，Excel 可直接打开，仓库已附）；
- 想换自己的数据：替换 CSV 读取部分，保持「条件列 + 结果列」结构即可，`qca_core` 的函数接口不变。

## 配套 AI 助手 skill（qca-cn 助手）

`skill/qca-cn/` 是一个 Claude Code / CodeBuddy / WorkBuddy 通用的 skill：装上后，用自然语言描述研究问题（或直接丢给它一份数据），助手会自动判断适用哪种 QCA 变体（csQCA / fsQCA / mvQCA / NCA / 面板动态 / 时间序列），给出样本规模建议与多模型组合策略，套用本仓库模板改写为可运行代码，跑完并用白话解读结果。

### 安装（三步）

1. 下载本仓库（Code → Download ZIP，或 `git clone`）并解压；
2. 把 `skill/qca-cn` 文件夹复制到 skills 目录：
   - Claude Code（Windows）：`C:\Users\你的用户名\.claude\skills\`
   - CodeBuddy：`C:\Users\你的用户名\.codebuddy\skills\`
   - WorkBuddy：`C:\Users\你的用户名\.workbuddy\skills\`
   - macOS/Linux（Claude Code）：`~/.claude/skills/`
3. 首次使用时，助手会询问代码库的存放位置，自动写入 `config.txt`，以后不用再问。

### 使用示例

- "我手头有 80 家企业 5 个条件的数据，想做组态分析，该用哪种 QCA？"
- "这份问卷数据（xlsx）能做 fsQCA 吗？顺便看看有没有必要条件。"
- "我的面板数据有 6 年，组态会不会随时间漂移？"

## 目录结构

```
qca-cn/
├── README.md
├── qca_core.py            # 核心算法库（校准/真值表/QM最小化/NCA/置换检验/绘图）
├── day01_*.py … day14_*.py  # 14 个教学脚本（固定随机种子，一键复现）
├── dayXX_data.csv 等       # 各案例模拟数据（脚本运行时也会自动重新生成）
├── figs/                  # 全部输出图表（34 张，300 dpi）
└── skill/qca-cn/          # QCA 组态分析助手 skill（复制到 skills 目录使用）
    ├── SKILL.md           # 工作流主文件
    ├── references/        # 变体选型 / 样本规模 / 组合策略 / 数据体检 / 案例索引
    ├── scripts/数据体检.py  # 数据结构探针（csv/xlsx/dta）
    └── config.示例.txt     # 首次使用时由助手自动生成 config.txt
```

## 声明

全部数据为**教学模拟数据**（条件统一命名为 A/B/C/D/E 等，案例以 P00/R00/Case00 等编号代称），仅用于演示方法逻辑，不构成任何实证结论。
