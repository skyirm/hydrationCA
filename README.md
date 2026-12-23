# hydratica-repro

HydratiCA 的独立复现与扩展。HydratiCA 是 Bullard（NIST / Texas A&M）开发的水泥水化动力学元胞自动机模型：三维晶格、概率规则，**同时追踪固相物相与孔溶液化学**，是现有水化模型中唯一做到这一点的。原模型不公开源码，本项目依据论文重新实现。

- 算法：Bullard, *Modelling Simul. Mater. Sci. Eng.* **15** (2007) 711–738
- 并行化与验证算例：Bullard 等, *MSME* **18** (2010) 025007

## 当前状态（v0.3.0）

| 已实现并验证 | 尚未实现 |
|---|---|
| 溶解/沉淀（DISS/PREC）、均相反应（HOMO）、**成核（式 18–19，均相/异相）**、产物层钝化；完全混合与随机游走传输；Davies / 扩展 Debye–Hückel 活度；温度依赖（细致平衡精确成立）；**高阶反应（钙矾石，15 个反应物 cell）** | 多固相及多固相产物反应（C₃S → C-S-H + CH）；真实水泥化学；热力学数据库导入；并行 |
| 2007 年论文算例 1/3/5/6 全部对上；算例 7（成核）定性复现；2010 年 CH/纯水 100³ 算例速率偏差 ≤ 0.5%、平衡偏差 ≈ 0.5%（络合的算子分裂误差，来源明确）；2010 年钙矾石平衡与热力学参考差 ≤ 0.01 mmol/L、与 GEMS 差 ≤ 0.05 mmol/L | 真实水泥浆体演示（论文 2010 第 3.4 节） |
| NumPy 参考引擎 + C++/Cython 内核（同语义，交叉一致）；`pip install -e .`；21 项回归测试 | 100³ 每步 27 ms，待优化 |

详细结果与路线图见 [docs/PROGRESS.md](docs/PROGRESS.md)。

## 目录

```
hydratica/            代码包
  chemistry.py        物种/固相/反应、Arrhenius、van't Hoff、活度模型
  numpy_engine.py     NumPy 参考引擎（oracle）
  cpp/core.hpp        C++ 内核；hydratica_core.pyx Cython 封装；build.py 构建脚本
  simulation.py       统一门面 Simulation(engine="auto"|"cpp"|"numpy")
  verify_2007.py      论文算例 1/3/5/6
  ch_case_2010.py     2010 年 CH/纯水 100³ 算例（--walk 随机游走演示）
  nucleation_case_2007_ex7.py   算例 7：成核与微结构（有种 / 无种）
  ettringite_case_2010.py       2010 年钙矾石平衡算例（含 NaOH 变体）
tests/                pytest 回归测试（21 项）
docs/
  ARCHITECTURE.md     架构设计、数据模型、时间步算法、与论文的差异、扩展路线 E1–E8
  PROGRESS.md         进度、验证结果、技术债、换机恢复指南
  文献索引.md          论文清单（Zotero key、DOI、本地 PDF）
  精读报告/           8 方向对比、水平集三部曲与 AI 驱动、HydratiCA 算法复现笔记
  papers/             HydratiCA 谱系原始论文 PDF（9 篇）
  results/            100³、算例 7、钙矾石的运行输出
```

## 快速开始

```bash
pip install -r requirements.txt
pip install -e .                     # 构建内核（无 C++ 编译器时：HYDRATICA_NO_CPP=1 pip install -e .）
python -m pytest                     # 21 项回归测试，约 30 s
python -m hydratica.verify_2007      # 2007 年论文四个算例，约 1 分钟
python -m hydratica.ettringite_case_2010          # 钙矾石平衡，约 5 s
python -m hydratica.nucleation_case_2007_ex7 --quick   # 成核算例，约 1 分钟
python -m hydratica.ch_case_2010     # 100³，三个温度，约 8 分钟
```

改过 `hydratica/cpp/core.hpp` 或 `.pyx` 后：`python -m hydratica.cpp.build`。

## 文档

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 设计与扩展路线
- [docs/PROGRESS.md](docs/PROGRESS.md) — 进度与换机恢复
- [docs/文献索引.md](docs/文献索引.md) — 文献
- [hydratica/README.md](hydratica/README.md) — 算法细节、验证表、限制、MinGW 构建补丁
