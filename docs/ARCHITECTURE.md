# 软件架构设计 — hydratica-repro

> 状态：v0.1.0（2026-12-22）。本文是设计意图与扩展路线的权威描述；"已有"指代码已实现并通过测试，"规划"指尚未实现。

## 1. 目标与范围

**目标**：独立复现并扩展 HydratiCA——Bullard 在 NIST 开发的动力学元胞自动机水泥水化模型（三维晶格、概率规则、同时追踪固相物相与孔溶液化学）。原模型不公开源码，本项目的依据是论文：

- 算法定义与验证：Bullard, *Modelling Simul. Mater. Sci. Eng.* **15** (2007) 711–738
- 并行化与 CH/钙矾石验证：Bullard 等, *MSME* **18** (2010) 025007
- 应用：Bullard 2008 (*JACS*)、Bullard & Flatt 2010、Bullard 等 2015、2018

**当前范围**（已有）：单一固相的溶解/沉淀（DISS/PREC）、均相反应（HOMO）、完全混合与随机游走两种传输、理想/Davies/扩展 Debye–Hückel 活度、温度依赖（Arrhenius + van't Hoff）。

**规划范围**：成核；多固相与多固相产物的反应（C₃S → C-S-H + CH 等）；真实水泥化学（C₃S/C₂S/C₃A/C₄AF/石膏，C-S-H 固溶体，AFt/AFm）；热力学数据库导入；初始微结构生成；性能输出（放热、RDF、扩散）；并行。

## 2. 设计原则

1. **论文即规格**。每个算法决定可追溯到 2007 年论文的公式编号；论文中每个可复现的算例都是一条可执行的验证用例，带期望值。
2. **NumPy 先行，C++ 跟进**。`numpy_engine.py` 是参考实现（oracle），代码透明、易读；`cpp/core.hpp` 是性能实现，与之逐步骤同语义。新功能先在 NumPy 实现并通过论文算例，再移植到 C++，最后用统计交叉测试锁住两者一致。
3. **单位一律 SI**（mol、m、s；浓度 mol m⁻³，1 mol/L = 1000 mol m⁻³）。化学定义与引擎分离；平衡常数不直接输入——逆反应由 `reverse()` 从 k_fwd/K 生成，任何温度下细致平衡精确成立。
4. **一步 = 状态→状态的纯变换，可回滚**；不变量可检验：质量守恒 = cell 计数，电荷平衡 = 化学计量，DISS/PREC 面积相等，k_fwd(T)/k_rev(T) = K(T)。
5. **与论文的偏离必须显式记录**（见 §6），不得默默"修好"。

## 3. 分层与模块

```
Layer 4  基础设施   cpp/build.py · setup.py · pyproject.toml · tests/ · docs/
Layer 3  算例       verify_2007.py · ch_case_2010.py            （规划：cases/ · geometry.py · analysis.py）
Layer 2  门面       simulation.py  Simulation(engine="auto"|"cpp"|"numpy")
Layer 1  引擎       numpy_engine.py  ←同语义→  cpp/core.hpp + cpp/hydratica_core.pyx
Layer 0  化学       chemistry.py  Solute · Phase · Reaction · Activity · arrhenius · vanthoff · reverse
```

| 模块 | 职责 | 状态 |
|---|---|---|
| `chemistry` | 物种/固相/反应数据类；Arrhenius、van't Hoff；`reverse()`；`dissolution_precipitation()`；活度模型 | 已有 |
| `thermodb`（规划） | 从 PHREEQC / GEMS 数据库读取 log K(25 °C)、ΔH，自动生成反应对 | 规划（E5） |
| `geometry`（规划） | 球堆积、数字化、粒度分布、真实颗粒导入；目前 `pack_spheres/digitize/voxel_face_area` 临时放在 `ch_case_2010.py` | 待拆分（E4） |
| `numpy_engine` | 参考引擎 | 已有 |
| `cpp.core` | C++ 内核 | 已有，与 NumPy 当前语义同步 |
| `simulation` | 引擎无关的门面；历史记录 | 已有 |
| `cases`（规划） | 每个论文算例一个文件：算例 1/3/5/6（已有）、算例 7、钙矾石、C₃S | 部分已有 |
| `analysis`（规划） | 相分数、孔隙率、模拟量热、两点相关/RDF、随机游走扩散系数 | 规划（E6） |

依赖方向只向下：算例 → 门面 → 引擎 → 化学。引擎不 import scipy；只有算例与 `analysis` 可以。

## 4. 数据模型

- **晶格**：`nx, ny, nz`，简单立方，格距 λ；目前仅周期边界；邻接表 `nbr[6, ns]`（C++ 中为 `nbt`）。
- **状态**：`Ns[nspec, ns]` 溶质 cell 数/格点（浮点存储，取整数值；mean 模式下为均值）；`Np[nphase, ns]` 固相 cell 数/格点；`Nfull[p] = round(1/(ξ V_m))`。
- **浓度**：`c = ξ·N`（mol m⁻³）。**液相格点** = 非满格点（Σₚ Np[p]/Nfull[p] < 1），记 `n_liq`；平均浓度 = 总 cell 数 × ξ / n_liq。
- **反应**：`Reaction(kind, reactants{物种:ν}, products{物种:ν}, phase, k298, dH_act, T298, K298, dH_rx, nuc)`。每个事件：消耗各溶质反应物 ν 个 cell，（溶解）恰好 1 个固相 cell 或（沉淀）生成 1 个固相 cell。一个固相 cell = ξλ³ mol。`K298/dH_rx` 记录可逆对的平衡常数，供成核计算饱和指数 K(T)；`nuc`（`Nucleation(k0, W_tilde, mode, phases)`）只用于 PREC，开启成核通道。
- **传输**：`transport ∈ {mix, walk}`；`mix_style ∈ {multinomial（逐 cell 多项式重分布）, mean（均值浓度）}`。
- **通道（channel）**：一个反应，或 PREC 反应附带的成核通道；步长选择、施加、回滚都以通道为单位。
- **规划扩展**：反应物/产物允许固相项 `(phase, cells)`；非周期边界的邻接表（−1 表示无邻居）。

## 5. 时间步算法

```
step(t_end):
  flags()                     # isfull, n_liq, iface[p]（含固相且至少一个空近邻）
  totals/cmean → gamma        # 活度系数由平均浓度的离子强度算出
  snapshot = (Ns, Np, totals, rng)          # 供回滚
  loop ≤ 12 次:
    τ = min( λ²/(6·D_max)  [walk],  p_max/ρ_max,  τ_try,  tau_max,  t_end − t )
    transport: layout()  [mix]  或  walk(τ)
    apply(τ):  对每个反应、每个格点：p = ρ·τ；cnt = floor(p) + Bernoulli(p − floor(p))；受可用量封顶
    复查：violated（某反应想要的溶质多于可用量） 或 ρ_post·τ > p_max  → 回滚，τ_try = min(0.5τ, 0.9·p_max/ρ_post)
  commit: t += τ
```

| 反应 | ρ（每单位 τ） | 作用格点 |
|---|---|---|
| HOMO（n 级） | `k ξ^(n−1) Π γᵢ^νᵢ (Nᵢ)_ν` | 液相格点 |
| DISS | `k / (ξ λ)` | 界面格点 |
| PREC（n 级） | `k ξ^(n−1) / λ Π γᵢ^νᵢ (Nᵢ)_ν` | 与 DISS 同一组界面格点；满格点从空近邻取反应物并向外生长 |
| NUC（式 13、18、19） | `k_nuc ξ^(n−1) Π (Nᵢ)_ν`，`k_nuc = k0 exp(−W̃*/(T³ ln²K))`，`K = Π aᵢ^νᵢ / K_eq(T)`，K ≤ 1 时为 0 | 无模板的液相格点：全部（homo）或与指定固相表面相邻（hetero）；每格点每步至多 1 个核，之后按 PREC 生长 |

`(N)_ν` = N(N−1)…(N−ν+1)，质量作用项（论文式 6）。均匀（mean）模式下溶质按总量结算：HOMO 的总事件数 = `n_liq·m + Binomial(n_liq, frac)`，与逐格点 Bernoulli 同分布；**质量作用项用 N̄^ν 而不是 (N̄)_ν**——多项式完全混合下 N 服从泊松分布，其阶乘矩恰为 N̄^ν，这样 mean 模式才是随机模型的精确连续极限（否则高阶反应出问题：钙矾石沉淀有 15 个反应物 cell，N̄ < ν−1 时 (N̄)_ν 直接为 0）。

**ξ 决定成本**：ρ_DISS = k/(ξλ)，ρ_PREC、ρ_NUC ∝ c²/ξ。ξ 小（论文算例 1–6 的 0.025）时快速溶解相的 propensity 达 10⁵ s⁻¹，τ 只有几微秒——这就是"模拟一小时需数千万步"的来源。实用上取较大的 ξ（每格点更少 cell）：mean 模式下 ξ 只通过 N̄(N̄−1) 起作用，multinomial 模式下它决定 occupancy 噪声。

**不变量与测试映射**

| 不变量 | 检验方式 | 测试 |
|---|---|---|
| 质量守恒 | 事件只按计量增减 cell；`overdraft == 0` | `test_example5…`（overdraft 断言） |
| 电荷平衡 | 化学计量自带 | `test_charge_balance_is_conserved` |
| DISS/PREC 面积相等 → 平衡精确满足 K | 从过饱和与纯水两侧回到同一值 | `test_example5_ch_equilibrium_from_both_sides` |
| 细致平衡 k_fwd(T)/k_rev(T) = K(T) | `check_detailed_balance` | `test_detailed_balance_holds_at_every_temperature` |
| NumPy ≡ C++ | 同一体系两种引擎 | `test_cpp_kernel_matches_numpy_reference`（mean 与 multinomial 两种模式） |

## 6. 与论文的差异与补充（必须保留在此记录）

1. **式 (10) 的 ξ 指数只数溶质反应物**。印刷式对纯固相溶解给出 kτ/λ，量纲不成立，且与论文自己的算例 3（200 个界面格点、斜率 8.997×10⁻¹⁵ mol/s ⇒ 66.7 事件/s/格点 = k/(ξλ)）相差 40 倍。
2. **界面规则**。完全混合时溶质只分布在非满格点；薄片最外层一开始就是满的，若沉淀只在本格点取反应物则形成假平衡（复现时曾得到 22 mmol/L 而非 11.81）。现规定满格点的沉淀事件从空近邻取反应物、新 cell 放入该近邻。
3. **步长保护**（论文未讨论）。一步之内，前一个反应生成的产物可使后一个反应的 p > 1（快速可逆络合的典型情形），被"可用量封顶"后会吃掉全部新生产物。加入步后检查 + 回滚。
4. **`tau_max`**（论文未讨论）。算子分裂对快速可逆反应只有一阶精度：定点解 CaOH⁺ = K·Ca·OH − δ，δ ≈ k_fast·τ·K·Ca·OH。要让误差可忽略需 τ ≪ 1/k_fast。
5. **未实现**：固–固界面的 ε 平滑、非周期边界、非计量固相（两个端元共沉淀）、阳离子吸附。
6. **论文本身的不一致**（引用前核对）：式 (41) 第二行符号（应为 ΔH₊* − ΔH_rx；算例 6 数值 57.48 = 75.36 − 17.88）；式 (23)–(25) 电荷符号互不自洽；2010 年论文络合速率常数正文 16.6 vs 表 3 0.063；2010 年 S/V = 1.43 μm⁻¹ 与等效粒径 4.2 μm 不自洽。
7. **算例 7 无法从论文定量复现**。ξ、τ 未给；式 (19) 按字面（W̃* = 2×10⁹ K³）在 298 K 的势垒为 75.5/(ln K)² kT，K > ~50 时已很小，与"种子上等到 c = 151 mmol/L 才首次成核"矛盾；k₀ = 2×10¹¹ "s⁻¹" 的量纲与式 (18) 不符（需要 (mol m⁻³)^(1−n) s⁻¹）。本项目保留论文的 W̃*，把 k₀ 作为文档化的选取值（3×10⁻⁵），只复现定性现象。
8. **钝化规则是本项目的解释**。论文只说"M(OH)₂ 提供不可渗透的屏障抑制 MO 继续溶解"；这里实现为：固相 p 的界面格点需要至少一个"无 p 且非满"的近邻，被满的产物层包围的 MO 因此不再是界面格点。
9. **mean 模式的质量作用项 = N̄^ν**（本项目定义）。论文没有"均值模式"；若把 (N̄)_ν 用在均值上，ν = 4、N̄ ≈ 2 时沉淀 propensity 偏低 5% 以上，ν 更大时直接归零。

## 7. 扩展路线（按优先级，含验收标准）

| 编号 | 扩展 | 设计要点 | 验收标准 |
|---|---|---|---|
| E1 ✅ | 成核 | **已实现**：`Nucleation(k0, W_tilde, mode, phases)` 挂在 PREC 反应上；成核通道参与步长选择与回滚；每格点每步至多 1 核。界面规则改为"近邻非满"以实现钝化。两引擎同步，交叉测试通过 | 算例 7 定性复现（`nucleation_case_2007_ex7.py`）：有种 50³ 首次成核 1 s / 102 mmol/L（论文 2 s / 151），MO 溶完，φ(M(OH)₂) 符合化学计量；无种随机游走首次成核 0.40 s、平均 c 仅 1.7（局部浓度效应），59 % MO 格点接触产物；**未复现** 60 s 包覆动力学（产物生长太慢）。定量复现不可能（§6 第 7 条） |
| E2 ✅ | 钙矾石算例（2010） | **已实现**：`ettringite_case_2010.py`。Ettringite ⇌ 6Ca²⁺ + 2Al(OH)₄⁻ + 3SO₄²⁻ + 4OH⁻（15 个反应物 cell 的沉淀），CaSO₄⁰、CaOH⁺ 络合，惰性 Na⁺ 物种用于 pH 变体；从 4× 过饱和的化学计量溶液出发，沉淀带到平衡。论文未给 k₄，取 10⁻⁸（不影响平衡值） | 达标：格点 vs 同一活度模型的 fsolve 最大差 **0.008 mmol/L**（纯水）、0.005（+5 mmol/L NaOH）；vs GEMS 最大差 0.043（Ca 1.805 / OH 1.333 / SO₄ 0.812 / Al 0.681 vs GEMS 1.80 / 1.29 / 0.84 / 0.66）。为此把 mean 模式的质量作用项改为 N̄^ν（§6 第 9 条）。注意高阶反应趋近平衡很慢，需 ~1000 s |
| E3 | 多固相产物与 C₃S 水化 | Reaction 的 reactants/products 允许固相项；格点容量由多相共享（Σ Np/Nfull ≤ 1）；固–固界面的 ε 平滑；C-S-H 用两个端元 | 对照 2008/2015/2018：诱导期、加速期形态；2018 年 nCT 7 h 溶解量在测量不确定度内 |
| E4 | geometry 模块 | 从 ch_case_2010 拆出；粒度分布（RRB）→ 球堆积 → 数字化；面积统计（模型/体素面/光滑）；真实颗粒导入 | 单球数字化体积误差 < 25%（r = 3 体素）；φ 误差 < 10% |
| E5 | thermodb | PHREEQC 数据库解析（llnl.dat、cement 数据）→ (log K₂₅, ΔH) → `reverse()` | 与手写 CH/CaOH⁺ 参数一致 |
| E6 | analysis | 相分数/孔隙率；模拟量热（每事件 × ΔH_rx）；两点相关函数；随机游走扩散 | 与 2010 年 RDF 结果定性一致 |
| E7 | 性能 | 当前 100³ 每步 27 ms（三次全扫描 + 回滚复查）。方向：只更新固相变化的格点附近、缓存 src、HOMO 在 mean 模式 O(1)（已做）、OpenMP 棋盘着色同步更新 | 100³ 每步 < 10 ms；结果与串行一致 |
| E8 | 真实水泥 | CEMHYD3D 水泥 133/115/116 的公开物相与粒度数据 | 与 Bentz 1997 的水化度/放热/收缩曲线对照 |

## 8. 测试策略

`tests/test_quick.py`（< 1 分钟）：化学（细致平衡、单位换算、活度）、论文算例的短版本（1、3、5）、电荷平衡、几何、NumPy–C++ 交叉（两种 mix_style）。

新增功能的规矩：(a) NumPy 单元测试；(b) 若有论文算例，数值对照并写入 `docs/精读报告/03_…` 的验证算例表；(c) C++ 交叉测试；(d) `python -m hydratica.verify_2007` 必须继续通过。

## 9. 构建与部署

- `pip install -e .`：pyproject 的 build 依赖 setuptools、Cython、numpy；没有 C++ 编译器时设 `HYDRATICA_NO_CPP=1` 退回 NumPy。
- `python -m hydratica.cpp.build`：就地重建。Windows 上有 `cl.exe` 用 MSVC，否则 MinGW（脚本自动处理两处补丁：去掉 ucrt/vcruntime 导入库；复制 `libwinpthread-1.dll` 到 `.pyd` 旁）。
- `.pyd`、`.cpp`（Cython 产物）、`libwinpthread-1.dll` 不入库，换机重建。

## 10. 编码约定

- 两个引擎的函数名一一对应（`_flags/update_flags`、`_layout/layout`、`_walk/walk`、`_all_rho/rho_max_all`、`_apply/apply`、`step`）；改一处必改另一处，并更新 §5 的表。
- 所有公式注释带论文公式编号；所有经验参数写明来源（论文 / 本项目选取）。
- 中文用于文档，英文用于代码标识符与注释。
