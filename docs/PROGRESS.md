# 进度记录

> 最后更新：2026-12-23。换机继续开发时先读本文 §7，再看 `ARCHITECTURE.md`。

## 0. 一句话状态

HydratiCA 的核心算法（溶解/沉淀/均相反应 + 成核 + 完全混合/随机游走）已在 NumPy 与 C++/Cython 两个引擎上独立实现，并通过 2007 年论文算例 1/3/5/6、算例 7 的定性检验、2010 年 CH/纯水 100³ 算例与钙矾石平衡算例的验证；多固相产物、真实水泥化学尚未实现。

## 1. 开发环境（本机，供对照）

| 项 | 值 |
|---|---|
| OS | Windows（x64） |
| Python | 3.11.1（python.org 官方版，MSVC 构建） |
| 包 | numpy 2.4.6、scipy 1.17.1、Cython 3.3.2、pytest、setuptools |
| C++ 编译器 | MinGW-w64 g++ 8.1.0（x86_64-posix-sjlj，msvcrt 运行时，`C:\MinGW\mingw64\bin`）；无 MSVC |
| git | 2.55 |
| Zotero | 数据目录 `D:\zotero`，附件在 `D:\zotero\storage\<附件key>\` |
| 项目根 | 本目录（`pyproject.toml` 所在处） |

## 2. 已完成（2026-12-22）

- [x] **文献调研**：Zotero 检索水化模拟建模类文献，梳理 8 个方向；精读 8 篇代表作 + 水平集三部曲 + AI 驱动 5 篇 → `docs/精读报告/01、02`
- [x] **2007 算法论文精读**（面向复现）：42 个公式转写、7 个验证算例参数表、两处需修正的公式 → `docs/精读报告/03`
- [x] **确认原模型无公开源码**（GitHub 无仓库；Bullard 课题组页面仅限合作获取）
- [x] **NumPy 参考引擎** `hydratica/numpy_engine.py`；算例 1/3/5/6 验证通过
- [x] **C++ 内核 + Cython 封装** `hydratica/cpp/`；MinGW 构建补丁；与 NumPy 交叉一致
- [x] **2010 CH/纯水 100³ 算例** `hydratica/ch_case_2010.py`（三个温度 + 随机游走演示）
- [x] **打包与测试**：`pyproject.toml`、`setup.py`、`pip install -e .` 可用；`tests/test_quick.py` 10 项通过
- [x] **原始资料入库**：`docs/papers/`（9 篇 PDF）、`docs/results/`
- [x] **E1 成核**：`Nucleation` 数据类、成核通道、界面"近邻非满"规则（钝化）、两引擎同步；`nucleation_case_2007_ex7.py`；测试 16 项通过
- [x] **E2 钙矾石算例**（2026-12-23）：`ettringite_case_2010.py`（15 个反应物 cell 的沉淀、CaSO₄⁰/CaOH⁺ 络合、Na⁺ pH 变体）；mean 模式的质量作用项改为 N̄^ν；测试 21 项通过

## 3. 验证结果

**2007 年论文算例**（`python -m hydratica.verify_2007`，NumPy）

| 算例 | 论文 | 本复现 |
|---|---|---|
| 1 均相一级 A→M（6×10⁵ cells/site） | k_s = 5.0001×10⁻⁵ | 5.00017×10⁻⁵（+0.003%） |
| 3 平面溶解（k = 5 μmol m⁻² s⁻¹） | 斜率 8.997×10⁻¹⁵ mol/s，k_s = 4.998 | 9.0000×10⁻¹⁵，k_s = 5.0000 |
| 5 CH 可逆（纯水出发 / 过饱和出发） | 11.81 mmol/L | 11.81 / 11.81 |
| 5 Davies 活度 | 19.1 | 17.73（Davies 参数取法不同；实验 22） |
| 6 温度 308.15 K | 10.93 mmol/L | 10.92 |

**2010 年 CH/纯水算例**（`python -m hydratica.ch_case_2010`，C++，100³，λ = 1 μm，d = 4.2 体素，φ = 0.237；输出见 `docs/results/ch100_CH_water_2010case.txt`）

| T (K) | 初始速率 模拟 / 目标 (μmol m⁻² s⁻¹) | 平衡总 Ca 模拟 / 参考 (mmol/L) | 步数 | ms/步 |
|---|---|---|---|---|
| 293.15 | 4.84 / 4.83 (+0.1%) | 21.02 / 21.12 (−0.5%) | 6001 | 29.9 |
| 298.15 | 7.19 / 7.19 (0.0%) | 20.04 / 20.14 (−0.5%) | 6001 | 28.7 |
| 303.15 | 10.55 / 10.51 (+0.4%) | 19.13 / 19.25 (−0.6%) | 6001 | 28.7 |

（2026-12-23 用 mean 模式的新定义 N̄^ν 重跑；此前 21.14 / 20.16 / 19.25 中 N̄(N̄−1) 偏差恰好抵消了络合的算子分裂误差。现在剩余的 −0.5% 来源明确：CaOH⁺ 的分裂误差 ≈ k₋τ × 4.46 mmol/L ≈ 0.1 mmol/L，把 `--tau-max` 减半即可再降一半。）

**一致性**：NumPy 与 C++ 在 10³–16³ 上浓度差 < 0.5%，电荷平衡残差 0；随机游走 vs 完全混合（24³，λ = 2.5 μm，2 s）总 Ca 1.159 vs 1.163 mmol/L；成核体系（8³，mean 模式）两引擎固相 cell 数差 < 8%、成核次数相同。

**2007 年论文算例 7（成核与微结构，MO 水化）**（`python -m hydratica.nucleation_case_2007_ex7`，C++；输出见 `docs/results/ex7_nucleation_2007case.txt`）。参数选取：W̃* = 2×10⁹ K³（论文），k₀ = 3×10⁻⁵ (mol m⁻³)⁻² s⁻¹ 与 ξ = 50 mol/cell 为本项目选取（论文未给，且其 k₀ 量纲不自洽，见 `ARCHITECTURE.md` §6）。

| 情形 | 首次成核 | 结果 |
|---|---|---|
| 有种：50³、λ = 4 μm、MO 球 20 μm、φ = 0.051，惰性种子，完全混合 | t = 1 s，c_M = 102 mmol/L（论文 2 s、151） | 52 次成核；MO 在 300 s 内溶完（φ → 0.0002）；φ(M(OH)₂) = 0.098 符合化学计量；c_M 峰值 822 mmol/L（9.8 s）后降至 48.5，趋向 11.81 |
| 无种 + 表面成核，完全混合（28³ 对照） | 6 s 内无成核 | 平均 c_M 仅 27 mmol/L——没有局部梯度就到不了成核阈值 |
| 无种 + 表面成核，随机游走（28³，λ = 8 μm，6 s） | t = 0.40 s，平均 c_M = 1.7 mmol/L | 31 次成核，由局部浓度触发（论文的核心观察）；59 % 的 MO 格点接触 M(OH)₂。**未复现**：产物生长极慢，"60 s 被包覆、钝化"没有出现 |

**2010 年论文钙矾石平衡算例**（`python -m hydratica.ettringite_case_2010`，C++，16³，mean 模式，ξ = 0.5，从 4× 过饱和出发，1000 s；输出见 `docs/results/ettringite_2010case.txt`）

| 物种 | 格点模型 | fsolve（同一活度模型） | GEMS（论文） | HydratiCA（论文） |
|---|---|---|---|---|
| Ca²⁺ | 1.805 | 1.797 | 1.80 | 1.83 |
| OH⁻ | 1.333 | 1.327 | 1.29 | 1.31 |
| SO₄²⁻ | 0.812 | 0.809 | 0.84 | 0.85 |
| Al(OH)₄⁻ | 0.681 | 0.678 | 0.66 | 0.67 |

mmol/L。格点 vs fsolve 最大差 0.008（目标 ≤ 0.05）；vs GEMS 0.043，差异来自活度模型（本项目 EDH + Kielland，Al(OH)₄⁻ 的 Kielland 参数为假定值；GEMS 用 SIT）。加 5 mmol/L NaOH 的变体：格点 vs fsolve 0.005。论文未给 k₄，取 10⁻⁸ mol m⁻² s⁻¹（不影响平衡）。

## 4. 已知问题与技术债

| # | 问题 | 影响 | 处理建议 |
|---|---|---|---|
| T1 | 100³ 每步 27 ms：`update_flags`、`rho_max_all`、`apply`、回滚复查各扫一遍全格点 | 120 s 物理时间 ≈ 3 分钟/温度 | E7：只更新固相变化附近的格点；缓存 `src`；OpenMP 棋盘着色 |
| T2 ✅ | mean 模式下 `(N̄)(N̄−1)` 比 N̄² 低 1/N̄ | 已解决：改为 N̄^ν（泊松阶乘矩），mean 模式成为随机模型的精确连续极限；CH 100³ 结果已重跑刷新 | — |
| T3 | 回滚最多 12 次后接受（m 次规则） | 极端情况下精度下降 | 记录回滚次数；若频繁触发则自动减小 tau_max |
| T4 | 数字化偏差：球径 4.2 体素时模型界面面积只有光滑球的 57% | 定量速率/面积不可信 | 颗粒直径 ≥ 8–10 体素；或在 analysis 中报告三种面积 |
| T5 | 2010 论文参数缺失：ξ、τ、络合速率 k₂、钙矾石 k₄；S/V 与粒径不自洽 | 复现值含选取参数 | 本项目取值已写在 `ch_case_2010.py` 顶部；做 E2 时补充 |
| T6 | ε 平滑、非周期边界、非计量固相未实现；成核已实现（E1） | 无法跑 C₃S 与真实水泥 | 见路线图 |
| T7 | `pack_spheres/digitize` 仍放在算例脚本里 | 复用不便 | E4 拆出 `geometry.py` |
| T8 | **ξ 决定成本**：ρ_DISS = k/(ξλ)。ξ = 0.025 时快速溶解相（k = 0.01）的 propensity 达 10⁵ s⁻¹，τ 几微秒、数百万步；ρ_PREC、ρ_NUC ∝ c²/ξ 同样随之爆炸 | 大格子跑不动；本次两次测试因参数不当各跑了一小时才杀掉 | 每个算例先估算 ρ 再定 ξ；在算例脚本里加"预估步数"提示 |
| T9 | 成核移植到 C++ 时的两个 bug，均由交叉测试抓出：成核块放在 PREC 分支内（无固相时被 `continue` 跳过——恰恰最需要成核时）；均匀模式活度漏乘 ξ | 若无交叉测试将无声出错 | 保持"NumPy 先行 + 交叉测试"的流程；门面 `set_solids` 也曾因每次清空整个 Np 出错，已修 |
| T10 | 算例 7 不能定量复现（论文 k₀ 量纲不自洽、W̃* 按字面使势垒过小、ξ/τ 未给） | 只能定性对照 | 若能联系 Bullard 拿到原始输入，可反推其归一化 |
| T11 | 高阶反应（钙矾石，15 个反应物 cell）趋近平衡极慢：从 4× 过饱和出发仍需 ~1000 s 模拟时间、5 万步；论文的 k₄ = 10⁻¹⁹ 根本跑不到平衡 | 钙矾石动力学模拟成本高 | 平衡验证用较大的 k；动力学研究需先估算时间尺度 |
| T12 | 钙矾石 fsolve 参考值曾漏掉 Na⁺ 对离子强度的贡献（5 mmol/L 时偏差 5%），被"格点 vs 参考值不随时间收敛"暴露 | 已修 | 参考值函数要与引擎共用同一活度模型与全部物种，测试 `test_reference_satisfies_its_own_equations` 守住 |

## 5. 文库（Zotero）数据问题备忘

- `VFZKYA79`（Bentz 1997）PDF 无文本层，Zotero 全文检索不到，可对其 OCR。
- `27Y83GVW`（HydratiCA 2010）原有的两个错误附件（Brambilla 2006）已不在条目下，正确全文为附件 `4CP7J727`。
- 重复条目：`57ZFDA3I/H7K6BUYX`、`LIKP7QVT/UK289L4J`、`UQA5JMPS/Z59FI6WB`、`MHPWEV3X/IWKFE7AA`、`W8JVLTAB/7GKBVNIB`。
- 论文内部不一致（引用前核对）：Bullard 2007 式 (10)(41)、(23)–(25)；Bullard 2010 络合速率常数；Martin 2024 势垒斜率；CEMBOARD 式 (10) Arrhenius 符号等，详见精读报告。

## 6. 下一步路线图

与 `ARCHITECTURE.md` §7 编号对应，按优先级：

1. ~~E1 成核~~ **已完成（定性）**，见 §3。
2. ~~E2 钙矾石算例~~ **已完成**，见 §3。
3. **E3 多固相产物** → 下一步。Reaction 支持固相项；多相共享容量；ε 平滑；跑 C₃S 水化并对照 2008/2015/2018。
4. **E4 geometry**、**E5 thermodb**、**E6 analysis**、**E7 性能**、**E8 真实水泥**。

每完成一项：更新本文 §2/§3，运行 `python -m pytest` 与 `python -m hydratica.verify_2007`，提交。

## 7. 在另一台电脑上继续

1. 复制或克隆整个项目根目录（含 `.git`）。PDF 在 `docs/papers/`，不依赖 Zotero。
2. 安装 Python ≥ 3.10（建议 3.11）与 `numpy ≥ 2.0`、`scipy`：`pip install -r requirements.txt`。
3. C++ 内核（可选但 100³ 需要它）：
   - Windows + MSVC Build Tools：直接 `pip install -e .`；
   - Windows + MinGW：`pip install -e .`（脚本自动选择 `--compiler=mingw32`，并把 `libwinpthread-1.dll` 复制到 `.pyd` 旁）；本机验证过的组合是 python.org Python + MinGW-w64 8.1（msvcrt）；
   - 没有编译器：`HYDRATICA_NO_CPP=1 pip install -e .`，只用 NumPy 引擎（100³ 会很慢，32³ 可跑）。
4. 验证：`python -m pytest`（10 项，约 20 s）→ `python -m hydratica.verify_2007`（约 1 分钟）。
5. 改了 `cpp/core.hpp` 或 `.pyx` 后必须重新构建：`python -m hydratica.cpp.build`。**不要在后台有进程正在使用旧 .pyd 时重建**（Windows 会拒绝覆盖或破坏文件）。
6. Zotero：换机后数据目录不同，`docs/文献索引.md` 里的附件路径需相应调整；项目本身不依赖 Zotero。

## 8. 关键文件索引

| 文件 | 内容 |
|---|---|
| `README.md` | 项目入口 |
| `docs/ARCHITECTURE.md` | 架构设计、数据模型、时间步算法、与论文的差异、扩展路线 |
| `docs/PROGRESS.md` | 本文 |
| `docs/文献索引.md` | 论文清单（Zotero key、DOI、本地 PDF） |
| `docs/精读报告/01` | 水泥水化模拟 8 方向精读对比 |
| `docs/精读报告/02` | 水平集三部曲与 AI 驱动精读对比 |
| `docs/精读报告/03` | HydratiCA 算法复现笔记（Bullard 2007）：公式、算例参数、修正 |
| `hydratica/README.md` | 代码包说明（算法、验证、限制、构建） |
| `hydratica/nucleation_case_2007_ex7.py` | 算例 7：成核与微结构（有种 / 无种，混合 / 随机游走） |
| `hydratica/ettringite_case_2010.py` | 2010 年钙矾石平衡算例（含 NaOH 变体）与热力学参考值 |
| `hydratica/cpp/core.hpp` | C++ 内核（与 `numpy_engine.py` 同语义） |
| `docs/results/` | 100³ 与算例 7 的运行输出 |
