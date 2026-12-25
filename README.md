# hydratica-repro

HydratiCA 的独立复现与扩展。HydratiCA 是 Bullard（NIST / Texas A&M）开发的水泥水化动力学元胞自动机模型：三维晶格、概率规则，**同时追踪固相物相与孔溶液化学**，是现有水化模型中唯一做到这一点的。原模型不公开源码，本项目依据论文重新实现。

- 算法：Bullard, *Modelling Simul. Mater. Sci. Eng.* **15** (2007) 711–738
- 并行化与验证算例：Bullard 等, *MSME* **18** (2010) 025007

## 当前状态（`main`：v0.6.0；分支 `implicit-diffusion`：加了隐式扩散，尚未并入）

| 已实现并验证 | 尚未实现 |
|---|---|
| 溶解/沉淀（DISS/PREC）、均相反应（HOMO）、**成核（式 18–19，均相/异相）**、产物层钝化；完全混合与随机游走传输；Davies / 扩展 Debye–Hückel 活度；温度依赖（细致平衡精确成立）；**高阶反应（钙矾石，15 个反应物 cell）**；**多固相与多固相产物、C₃S 水化机理（Bullard 2008：C₃S、C-S-H(m)/(I)/(II)、CH）**；mean 模式沉淀/成核通道的 ODE 积分（消除快可逆对与痕量反应物的刚性）；多孔产物（`packing`）；**Bullard 2015 参数集所需的引擎扩展：溶解亲和律、产物遮挡律、经典成核理论成核速率、瞬态水相平衡、可渗透相；亲和律溶解在该步的准稳态组成上与沉淀耦合积分**；**Bullard 2018 参数集：C-S-H 理想固溶体 + 立方生长律（`chemistry.Growth`）、两级 L 稳定 SDIRK 积分器、受空间限制的生长、成核在时间上分辨（`nuc_tau`）**；**（分支）隐式扩散 `transport="diffuse"`：后向欧拉 + 共轭梯度，无 λ²/(6D) 步长限制，固相传递因子、水库格点** | 真实水泥化学（C₂S/C₃A/C₄AF/石膏、理想固溶体以外的固溶体）；热力学数据库导入；论文 2008 的 [Ca²⁺][OH⁻] 溶解减慢项（函数形式从未发表；作者 2015 年起改用有完整参数表的亲和律 + 遮挡律——已实现，见 [docs/精读报告/04](docs/精读报告/04_HydratiCA_关键参数来源_Bullard2008-2018.md)）；非理想（Nernst–Planck）扩散；带扩散的 C₃S 算例（L3 局部均值模式）；并行 |
| 2007 年论文算例 1/3/5/6 全部对上；算例 7（成核）定性复现；2010 年 CH/纯水 100³ 算例速率偏差 ≤ 0.5%、平衡偏差 ≈ 0.5%（络合的算子分裂误差，来源明确）；2010 年钙矾石平衡与热力学参考差 ≤ 0.01 mmol/L、与 GEMS 差 ≤ 0.05 mmol/L；**C₃S 水化（Bullard 2008 机理，50³，3 h，83 s）：Ca 平台 22 mM、Si 痕量、诱导→加速→完成的 α(t)，Ca/Si 1.5**；**C₃S 水化（Bullard 2015 参数集，25 h，12 s）：α(10 h) = 0.096、α(24 h) = 0.212（论文读图 ~0.10、~0.21），速率峰 0.0124 h⁻¹ 在 4.8 h（论文 0.0124 h⁻¹，5–5.7 h）**；**C₃S 颗粒团水化（Bullard 2018 参数集，51×51×37，7 h，14 s）：C-S-H 1.4–2.1 pmol（论文 1.957）、CH 5.0–7.7（7.950）、Ca/Si 1.666（1.667），C-S-H 铺满表面时 β_Tot 1.22（论文 ~1.3）**；**（分支）2007 年论文 §3.1 的理想扩散剖面（Fig. 1 虚线）：隐式步长为随机游走上限的 15 倍时与级数解最大差 0.8–1.4 mmol/L，两引擎逐点一致** | 真实水泥浆体演示（论文 2010 第 3.4 节）；2008 机理的诱导期与时间尺度（本项目 ~2 h 到 α = 0.9；论文同几何的 Fig. 10 为诱导期 ~100 min、α(10 h) ≈ 0.27——减慢项的函数形式从未发表）；2015 参数集的 CH 成核时刻（本项目 0.48 h，论文 ~1.6 h）、加速期（2–6 h 的 α 偏高 0.008–0.017）与产物组成（只有 C-S-H(I)）；2018 参数集的第一分钟与前 40 min（只形成 1 个 C-S-H 晶核而论文铺满表面；Ca 40 min 28–29 mmol/L，论文 37；CH ~150–180 min 成核，论文 17 min） |
| NumPy 参考引擎 + C++/Cython 内核（同语义，交叉一致）；`pip install -e .`；100 项回归测试（分支 implicit-diffusion 上 138 项） | 逐格点模式 100³ 每步 27 ms，待优化（mean 模式 C₃S 50³ 每步 51 ms，但只需 ~1600 步；2015 算例 0.11 ms/步，25 h 12 s；2018 算例 9.6 万格点 4.5–7 ms/步） |

详细结果与路线图见 [docs/PROGRESS.md](docs/PROGRESS.md)。关键参数在 Bullard 各篇论文中的出处（2008–2018 逐篇核对）见 [docs/精读报告/04](docs/精读报告/04_HydratiCA_关键参数来源_Bullard2008-2018.md)。**第一次接触本项目：先读 [docs/技术文档.md](docs/技术文档.md)**——从零讲起，解释程序每一步在算什么、为什么这样算、怎样验证，不需要水泥化学或数值计算的背景。

![机理图：格子里的固相、孔隙溶液和每个时间步里的四件事](docs/figures/schematic_1_lattice.png)

![C₃S 水化：中心切片随时间的变化](docs/figures/c3s_50_slice.png)

## 目录

```
hydratica/            代码包
  chemistry.py        物种/固相/反应（含理想固溶体 Growth）、Arrhenius、van't Hoff、活度模型
  numpy_engine.py     NumPy 参考引擎（oracle）
  cpp/core.hpp        C++ 内核；hydratica_core.pyx Cython 封装；build.py 构建脚本
  simulation.py       统一门面 Simulation(engine="auto"|"cpp"|"numpy")；水库格点 fix_concentration
  verify_2007.py      论文 §3.1（理想扩散）与算例 1/3/5/6
  ch_case_2010.py     2010 年 CH/纯水 100³ 算例（--walk 随机游走演示）
  nucleation_case_2007_ex7.py   算例 7：成核与微结构（有种 / 无种）
  ettringite_case_2010.py       2010 年钙矾石平衡算例（含 NaOH 变体）
  c3s_case_2008.py              Bullard 2008 C₃S 水化机理（五固相、介稳层、成核），出图
  c3s_case_2015.py              Bullard 2015 参数集的 C₃S 算例（亲和律、遮挡律、CNT 成核）
  c3s_case_2018.py              Bullard 2018 参数集的 C₃S 颗粒团算例（C-S-H 固溶体、立方生长律）
  plotting.py                   格点相图（中心切片 / 表面投影）与历史图
tests/                pytest 回归测试（100 项；分支 implicit-diffusion 上 138 项）
docs/
  技术文档.md         从零讲起的计算方法说明（格子、cell、速率、时间步、ODE 积分、验证），带机理图
  ARCHITECTURE.md     架构设计、数据模型、时间步算法、与论文的差异、扩展路线 E1–E8
  PROGRESS.md         进度、验证结果、技术债、换机恢复指南
  文献索引.md          论文清单（Zotero key、DOI、本地 PDF）
  精读报告/           8 方向对比、水平集三部曲与 AI 驱动、HydratiCA 算法复现笔记、参数出处核对
  papers/             HydratiCA 谱系原始论文 PDF（9 篇）
  results/            100³、算例 7、钙矾石、C₃S 算例（2008/2015/2018）的运行输出
  figures/            C₃S 水化的切片 / 表面 / 历史图
```

## 快速开始

```bash
pip install -r requirements.txt
pip install -e .                     # 构建内核（无 C++ 编译器时：HYDRATICA_NO_CPP=1 pip install -e .）
python -m pytest                     # 100 项回归测试（分支 implicit-diffusion 上 138 项），约 10 分钟
python -m hydratica.verify_2007      # 2007 年论文四个算例，约 2.5 分钟
python -m hydratica.ettringite_case_2010          # 钙矾石平衡，约 5 s
python -m hydratica.nucleation_case_2007_ex7 --quick   # 成核算例，约 1 分钟
python -m hydratica.c3s_case_2008 --quick          # C₃S 水化 32³、3 h，约 30 s，图写到 docs/figures/
python -m hydratica.c3s_case_2008 --n 50           # 50³，约 1.5 分钟
python -m hydratica.c3s_case_2015                  # 2015 参数集，25 h，约 12 s
python -m hydratica.c3s_case_2018                  # 2018 参数集，颗粒团，7 h，约 15 s
python -m hydratica.ch_case_2010     # 100³，三个温度，约 8 分钟
```

改过 `hydratica/cpp/core.hpp` 或 `.pyx` 后：`python -m hydratica.cpp.build`。

## 文档

- [docs/技术文档.md](docs/技术文档.md) — **从这里开始**：给不了解本项目的人的计算方法详解（带机理图）
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 设计与扩展路线
- [docs/PROGRESS.md](docs/PROGRESS.md) — 进度与换机恢复
- [docs/文献索引.md](docs/文献索引.md) — 文献
- [hydratica/README.md](hydratica/README.md) — 算法细节、验证表、限制、MinGW 构建补丁
