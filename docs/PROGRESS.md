# 进度记录

> 最后更新：2026-12-22。换机继续开发时先读本文 §7，再看 `ARCHITECTURE.md`。

## 0. 一句话状态

HydratiCA 的核心算法（溶解/沉淀/均相反应 + 完全混合/随机游走）已在 NumPy 与 C++/Cython 两个引擎上独立实现，并通过 2007 年论文算例 1/3/5/6 与 2010 年 CH/纯水 100³ 算例的验证；成核、多固相产物、真实水泥化学尚未实现。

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
| 293.15 | 4.85 / 4.83 | 21.14 / 21.12 | 6001 | 26.8 |
| 298.15 | 7.20 / 7.19 | 20.16 / 20.14 | 6001 | 26.7 |
| 303.15 | 10.56 / 10.51 | 19.25 / 19.25 | 6001 | 27.0 |

**一致性**：NumPy 与 C++ 在 10³–16³ 上浓度差 < 0.5%，电荷平衡残差 0；随机游走 vs 完全混合（24³，λ = 2.5 μm，2 s）总 Ca 1.159 vs 1.163 mmol/L。

## 4. 已知问题与技术债

| # | 问题 | 影响 | 处理建议 |
|---|---|---|---|
| T1 | 100³ 每步 27 ms：`update_flags`、`rho_max_all`、`apply`、回滚复查各扫一遍全格点 | 120 s 物理时间 ≈ 3 分钟/温度 | E7：只更新固相变化附近的格点；缓存 `src`；OpenMP 棋盘着色 |
| T2 | mean 模式下 `(N̄)(N̄−1)` 比 N̄² 低 1/N̄（ξ = 0.5 时 OH⁻ 约 1.4%），沉淀 propensity 偏低 | 平衡浓度偏高约 0.5% | 用更小的 ξ，或在 mean 模式改用 N̄² 并记录为偏离 |
| T3 | 回滚最多 12 次后接受（m 次规则） | 极端情况下精度下降 | 记录回滚次数；若频繁触发则自动减小 tau_max |
| T4 | 数字化偏差：球径 4.2 体素时模型界面面积只有光滑球的 57% | 定量速率/面积不可信 | 颗粒直径 ≥ 8–10 体素；或在 analysis 中报告三种面积 |
| T5 | 2010 论文参数缺失：ξ、τ、络合速率 k₂、钙矾石 k₄；S/V 与粒径不自洽 | 复现值含选取参数 | 本项目取值已写在 `ch_case_2010.py` 顶部；做 E2 时补充 |
| T6 | 成核、ε 平滑、非周期边界、非计量固相未实现 | 无法跑 C₃S 与真实水泥 | 见路线图 |
| T7 | `pack_spheres/digitize` 仍放在算例脚本里 | 复用不便 | E4 拆出 `geometry.py` |

## 5. 文库（Zotero）数据问题备忘

- `VFZKYA79`（Bentz 1997）PDF 无文本层，Zotero 全文检索不到，可对其 OCR。
- `27Y83GVW`（HydratiCA 2010）原有的两个错误附件（Brambilla 2006）已不在条目下，正确全文为附件 `4CP7J727`。
- 重复条目：`57ZFDA3I/H7K6BUYX`、`LIKP7QVT/UK289L4J`、`UQA5JMPS/Z59FI6WB`、`MHPWEV3X/IWKFE7AA`、`W8JVLTAB/7GKBVNIB`。
- 论文内部不一致（引用前核对）：Bullard 2007 式 (10)(41)、(23)–(25)；Bullard 2010 络合速率常数；Martin 2024 势垒斜率；CEMBOARD 式 (10) Arrhenius 符号等，详见精读报告。

## 6. 下一步路线图

与 `ARCHITECTURE.md` §7 编号对应，按优先级：

1. **E1 成核** → 论文算例 7（MO 水化）。改动点：`chemistry.Reaction` 增加 `NUC` 类型或 PREC 的 `nucleation=(k0, W_tilde)`；两引擎 `apply` 的 PREC 分支；新增 `verify_2007_example7`。
2. **E2 钙矾石算例**（2010）→ 新增物种 SO₄²⁻、Al(OH)₄⁻、CaSO₄⁰；选定 k₄；对照 GEMS 参考值。
3. **E3 多固相产物** → Reaction 支持固相项；多相共享容量；ε 平滑；跑 C₃S 水化并对照 2008/2015/2018。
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
| `hydratica/cpp/core.hpp` | C++ 内核（与 `numpy_engine.py` 同语义） |
| `docs/results/` | 100³ 运行输出 |
