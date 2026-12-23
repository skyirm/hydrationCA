# HydratiCA 关键参数来源 — Bullard 2008–2018 逐篇核对

- 日期：2026-12-23
- 问题：复现 Bullard 2008 的 C₃S 水化算例（E3）时，论文没给 ξ、τ、成核参数、溶解减慢项的函数形式、介稳层的植入方式。**作者后来的论文有没有给？**
- 核对的文献（Zotero key）：2008 JACS 91:2088（UDNRCET4）、2010 Bullard & Flatt JACS 93:1894（MF2UXDLF）、2010 Bullard 等 MSME 18:025007（27Y83GVW）、2015 Bullard/Scherer/Thomas CCR 74:26（JH765P38）、2016 Bullard & Scherer JACS 99:4137（PMC5988368）、2018 Bullard 等 JACS 101:1453（ULEDH2FM，PMC5988366）。旁证：THAMES 源码、Hu 等 NIST 报告（tsapps pub_id 920188）。
- 方法：2008、2010(B&F)、2015 逐页渲染核对每个数值（三份 PDF 的文本层都系统性丢失负号/上标或把公式压平，见 §12）；2010(并行) 用文本层；2016、2018 用 PMC 开放全文。**标“[推算]”的是本项目自己的计算或读图，不是论文原文**；§10 的数值由 `python -m hydratica.param_check_2015_2018` 生成（输出在 `docs/results/param_check_2015_2018.txt`）。

---

## 0. 结论

| 2008 缺的输入 | 找到了吗 | 出处 | 内容 |
|---|---|---|---|
| C₃S 溶解速率对溶液组成的依赖 | ✅ | 2015 / 2018 | **非线性亲和律**（2015 Eq.2）：k、lnK、C₁(=s)、r，回归自 Nicoleau–Nonat–Perrey 2013 的溶解实验 |
| 产物层对 C₃S 溶解的阻滞 | ✅ | 2015 / 2018 | **遮挡律**（Eq.8）：η、φ_max；介稳层 C-S-H(m) 与 “[Ca][OH] 反比”项被放弃 |
| 成核速率律与参数 | ✅ | 2015 / 2018 | 经典成核理论 Eq.9–12：I₀B、q、界面能 |
| C-S-H 的组成、溶解度、生长 | ✅ | 2015（两端元 + 线性生长）；2016/2018（固溶体 + 立方生长） | 两套不同的参数 |
| CH 溶解/沉淀速率 | ✅ | 2008 / 2010 起 / 2015 / 2018 | 2008 用 3.23×10⁻⁵；2010 起 7.2 μmol m⁻² s⁻¹（Tadros 1976） |
| 均相反应（络合、硅酸质子化） | ✅ | 2010 起 | 2008 没有任何均相反应 |
| 格距、格子尺寸、L/S、粒径 | ✅ | 2008 自身（复核更正） | λ = 1 μm，**4 × 4 × 24**，L/S 0.5/1/5 |
| 2008 式介稳层的半定量描述 | ⚠️ | 2015 §1.1 | “无需成核步骤、溶解度约为稳定相的 100 倍、阻挡水进入的能力约 1000 倍” |
| ξ | ❌ | — | 任何论文都没给 |
| τ、p_max | ❌ | — | 只有上限：τ ≤ λ²/D(OH⁻) ≈ 1.9×10⁻⁴ s；2018 说随机游走需要 ~10⁻⁵ s 量级 |
| 2008 两个减慢项的函数形式 | ❌ | — | 原文只有 “vary inversely with …”；作者 2015 年起换机理 |
| 2008 的成核能垒数值 | ❌ | — | 只有成核时刻的饱和指数 |
| 2008 的补充材料 | ❌ | — | 不存在（全文无 supplement / appendix / Table III） |

**一句话**：2008 那套机理（C-S-H(m) 层 + [Ca][OH] 减慢）的缺失参数**永远不会有了**——作者自己把它换掉了；但 **2015 起的新机理有一套完整、可溯源到实验的参数表**（2015 Table 1–3；2018 Table 2–3），这才是定量 C₃S 算例应当使用的输入。两套之中 **2015 的更接近本项目现有的引擎能力**（见 §11）。

---

## 1. Bullard 2008（JACS 91:2088）——复核结果

### 1.1 其实给了的数值参数（p. 2091–2094）

| 项 | 值 |
|---|---|
| 格距 | λ = 1 μm |
| 格子 | **4 × 4 × 24 = 384 个格点**，全周期边界（“chosen for computational efficiency and because larger-scale microstructural changes were not of direct interest”） |
| L/S | 0.5、1.0、5.0（Fig. 2–3）；Fig. 4–9 用 0.5；Fig. 10 用 0.6 |
| 固相几何 | S/V = 0.29 μm⁻¹（≈ 15 μm 的不规则颗粒，Garrault–Nonat 实验）；Fig. 10：单个数字化球，S/V = 0.86 μm⁻¹（≈ 8 μm），L/S = 0.6（Kondo–Ueda 实验） |
| 溶液 | [Ca²⁺] 固定在 11 或 22 mmol/L，或从纯水自由演化 |
| 温度 / 时长 | 298 K；600 min（Fig. 2–4、6、8、10） |
| 活度 | 扩展 Debye–Hückel；水的活度 = 1 |
| 反应 | 5 个异相反应（Table II），**没有均相反应** |

### 1.2 Table I（材料）

| 材料 | 式 | ρ (g/cm³) | V_m (cm³/mol) | 传递因子 | D° (10⁻⁹ m²/s) |
|---|---|---|---|---|---|
| H₂O | | 1.00 | 18.07 | 1.0 | 3.0 |
| C₃S | | 3.21 | 72.40 | 0.00 | — |
| C-S-H(m) | C₃S₂H₃ | 1.75 | 100.0 | 0.01 | — |
| C-S-H(I) | CSH₄ | 2.20 | 85.73 | 0.01 | — |
| C-S-H(II) | C₂SH₅ | 1.85 | 161.2 | 0.75 | — |
| Ca(OH)₂ | | 2.24 | 33.08 | 0.00 | — |
| Ca²⁺ / OH⁻ / H₂SiO₄²⁻ | | | | | 0.72 / 5.28 / 0.70 |

### 1.3 Table II（反应；k₊ = 溶解方向）

| 反应 | k₊ (mol m⁻² s⁻¹) | k₋ (mol m⁻² s⁻¹) | [推算] K = k₊/k₋ (log) | ΔH₊ (kJ/mol) |
|---|---|---|---|---|
| C₃S + 3H₂O ⇌ 3Ca²⁺ + H₂SiO₄²⁻ + 4OH⁻ | 1.0×10⁻⁵ | 3.3×10⁻⁴ | 3.0×10⁻² (−1.52) | −137.6 |
| C-S-H(m) ⇌ 3Ca²⁺ + 2H₂SiO₄²⁻ + 2OH⁻ | 2.9×10⁻⁷ | 4.0×10⁻¹⁰ | 7.3×10² (+2.86) | 20.0 |
| C-S-H(I) ⇌ Ca²⁺ + H₂SiO₄²⁻ + 3H₂O | 1.6×10⁻⁷ | 1.33 | 1.20×10⁻⁷ (−6.92) | 20.0 |
| C-S-H(II) ⇌ 2Ca²⁺ + H₂SiO₄²⁻ + 2OH⁻ + 3H₂O | 1.9×10⁻⁸ | 1.32×10⁴ | 1.44×10⁻¹² (−11.84) | 20.0 |
| Ca(OH)₂ ⇌ Ca²⁺ + 2OH⁻ | 3.23×10⁻⁵ | 0.7586 | 4.26×10⁻⁵ (−4.37) | −17.06 |

本项目 `c3s_case_2008.py` 的取值与表一致（已逐项核对）。[推算] 两处自洽检验：CH 近平衡 “[Ca²⁺] = 22、[OH⁻] = 41 mmol/L” → [Ca][OH]² = 3.7×10⁻⁵ ≈ K(CH) ✓；SI(II)/SI(I) 在 11 mM 时 0.37、22 mM 时 2.9，与论文的 300/800、600/200 一致 ✓。注意 ΔH 列的表头印作 ΔH₊，但数值（−137.6、−17.06）与 2010 并行论文 Table 3 的反应焓 ΔH_rx 相同。

### 1.4 仍然没有的

- **ξ**：只有定义。**τ**：只在 p = τD/λ² 里出现，p_max 全文未提。[推算] τ ≤ λ²/D°(OH⁻) = 1.9×10⁻⁴ s，故 600 min ≈ 10⁸ 步。
- **成核**：无速率式、无 k₀、无能垒、无界面能。仅有：成核速率 “exponentially dependent on the saturation index”（引 2007 MSME），以及成核时刻的饱和指数——11 mM Ca：C-S-H(I) ≈ 800、(II) ≈ 300；22 mM Ca：(I) ≈ 200、(II) ≈ 600。
- **两个减慢项**：原文 “the forward rate constant for dissolution of Ca₃SiO₅ was estimated from measurements recently reported by Damidot et al.¹⁶ … the rate constant itself is assumed to vary inversely with the local molar concentration of calcium and hydroxyl ions … [and] inversely with the volume fraction of the metastable hydrate”。没有方程。讨论部分说试过 “linear and exponential decreases” 都不行。→ 函数形式的原始出处是 **Damidot, Bellmann, Möser, Sovoidnich, Cement-Wapno-Beton 2007**（未获取）。
- **介稳层的植入方式**：只说 Fig. 7 显示 “C–S–H(m) forms a surface layer within seconds after wetting”。[推算] K(C-S-H(m)) = 725 使其不可能从溶液沉淀（任何溶液中 SI ≪ 1），所以它必然是未记录的**初始条件**——与本项目 E3 用 `coat` 的做法一致；2015 的回顾也确认它“无需成核步骤”（§4.6）。

### 1.5 可作基准的量

- Fig. 4（L/S 0.5，Ca 固定）：α(600 min) ≈ 0.165（22 mM）、0.103（11 mM）、0.14（自由）；22 mM 时诱导期 ≈ 100 min，11 mM 时没有。
- **Fig. 10（L/S 0.6，8 μm 球——对应本项目 E3 的几何）**：α(600 min) ≈ 0.265；诱导期与 100–200 min 的加速段与 Ca 固定 22 mM 时基本相同。
- 纯水起始（Fig. 9）：Ca、OH 先升到 ~10、18 mM，再缓升到最大 36、71 mM（~50 min），**CH 约 60 min 成核**后回落到 22、41 mM。
- Ca/Si：11 mM → 1.0；22 mM 从 1.5 升到 1.7。
- **Fig. 7（介稳层数量）**：C-S-H(m) 体积分数 1.4–1.75×10⁻⁴（占整个体系），单调下降，11 mM 时 ~100 min 归零，22 mM 时 ~300 min 归零。[推算] 相当于 ~1.5 nm 厚的均匀膜，即每个表面格点仅 ~1.5×10⁻³ 个体素——比本项目 E3 的 `G_COAT = 0.10` 小约两个数量级。

---

## 2. Bullard & Flatt 2010（JACS 93:1894）——两种抑制机理的参数集

HydratiCA；单个 5 μm C₃S 颗粒（34% 体积）、w/c = 0.6、λ = 1 μm、周期立方、298 K、800/400 min。**ξ、τ、p_max、格子数、成核能垒数值均未给**（溶液分辨率 “to the nearest μmol/L”，[推算] 即 1 cell ≈ 10⁻²¹ mol）。

| 反应 | A–C 位点失活（Table III） | D–E 钝化层（Table IV） |
|---|---|---|
| C₃S + 3H₂O ⇌ 3Ca²⁺ + H₂SiO₄²⁻ + 4OH⁻ | 5.2×10⁻⁷，log K = −17.0（“表观”值，让溶解在该 IAP 附近停止） | 2.5×10⁻⁷，log K = −9.16 |
| C-S-H(β) = CSH₃ ⇌ Ca²⁺ + H₂SiO₄²⁻ + 3H₂O | 1.2×10⁻⁶，−7.52 | 2.2×10⁻⁷，−7.52 |
| C-S-H(γ) = C₂SH₅ ⇌ 2Ca²⁺ + H₂SiO₄²⁻ + 2OH⁻ + 5H₂O | 1.0×10⁻⁶，−12.96 | 6.0×10⁻⁸，−12.96 |
| C-S-H(β,m) / (γ,m)（介稳端元） | — | 1.0×10⁻⁶，−6.66 / 1.6×10⁻⁷，−9.92 |
| Ca(OH)₂ ⇌ Ca²⁺ + 2OH⁻ | 7.19×10⁻⁶，−5.20 | 同 |
| CaOH⁺ ⇌ Ca²⁺ + OH⁻ | 0.06，−1.22 | 同 |

k₊ 单位 mol m⁻² s⁻¹（最后一行为均相，表头单位不适用）。传递因子 L：H₂O 1、C₃S 0、C-S-H(β) 0.01、(γ) 0.05、介稳 10⁻⁴、CH 0。D°：Ca²⁺ 0.72、OH⁻ 5.28、CaOH⁺ 0.70、H₂SiO₄²⁻ 0.70。C-S-H 的 ρ = 2110 kg/m³、ν̄ = 108 cm³/mol。

**亚格点修正**（p. 1898，适用于 A–E）：产物在格点内的有效厚度 δ = 体积 / 格点截面积（1 μm²），
```
k₊(δ) = k₊(0) − min(k₊(0), (1 − L)δ)          （原文；只在 δ < 1 格点时适用）
```
按排版量纲不自洽；与文字（“从 k₊(0) 线性下降”）一致的读法是 k₊(δ) = k₊(0)·[1 − min(1, (1 − L)·δ/λ)]（[推算]，非原文）。

**速率律只有初等形式** rate = k₊(1 − β)，无 [Ca][OH] 项：“Experimental data needed to infer the exact rate laws have not yet been obtained for any of the individual reactions involved in cement hydration.”

**成核**：只给位置与时间。A–C 中 C-S-H 在 10 s 内成核；D–E 中 “the assumed work of nucleation of C–S–H(β) and C–S–H(γ) are somewhat greater … so that the first precipitation of stable C–S–H occurs after about 80 min”。CH 在 A 中 60.3 min 成核（之后仍保持 β = 2.5 的过饱和），在 D 中 ~90 min，远离颗粒。

**基准曲线**（读图，±2–5%）：

| t (min) | 50 | 100 | 140 | 150 | 200 | 280 | 300 | 400 | 800 |
|---|---|---|---|---|---|---|---|---|---|
| A（位点失活，纯水）α | 0.009 | 0.02 | — | 0.07 | 0.12 | — | 0.23 | 0.335 | 0.495 |
| D（钝化层）α | 0.002 | 0.002 | 0.043 | 0.052 | — | 0.227 | — | 0.299 | — |

A：Ca 总量升到 ~41 mM（60 min）→ CH 成核后降到 21–25 mM；Si 2–10 μM。D：Ca 峰 ~70 mM（90 min）→ 21–25 mM。

**判据**：禁止 CH 沉淀时，位点失活机理下 Stage 2 延长约 7 倍（算例 C），钝化层机理下无影响（算例 E）。

作者的限定：“considerable caution is warranted … especially concerning their quantitative accuracy … we expect that the simulation results are qualitatively valid”。

---

## 3. Bullard, Enjolras, George, Satterfield, Terrill 2010（MSME 18:025007）

并行化（MPI ghost 层；100³ 体系 448 进程时通信占 65%）。对本问题的价值在三处：

1. **2008 年算例的规模**：“past simulations necessarily have been confined to very small systems, **no more than 1000 lattice sites with a lattice spacing of 1 µm**”——与 §1.1 的 384 格点一致。
2. **参数是假设的直接证据**：Table 3 表注 a = “**Assumed based on prior simulations**”（C₃S、C₃A、C-S-H(I)/(II)、钙矾石、单硫盐、C₄AH₁₉、络合反应的 k₊ 都属此类）；b = Nagra/PSI 热力学表；c、d = 由晶体生长数据推断。该表（C₃S + C₃A + 石膏，固相体积分数 0.32）：C₃S 5.2×10⁻⁷ / log K −17.0 / ΔH −137.6；C-S-H(I) 4.2×10⁻⁷ / −7.52；C-S-H(II) 5.0×10⁻⁷ / −12.96；CH 7.2×10⁻⁶ / −5.2 / −17.1；C₃A 2.0×10⁻⁶ / −10.3；石膏 2.0×10⁻⁵ / −4.48。
3. **作者自述的缺陷**：“the length of the induction period shown in the figure is shorter than the 1 to 3 h that is commonly observed. Evidently, one or more of the reaction rate constants in table 3 should be decreased, or the nucleation energy barriers need to be adjusted …”

另给出 CH 的完整一套（298 K）：k₁ = 7.2 μmol m⁻² s⁻¹（Tadros 1976）、溶解活化能 57.5 kJ/mol、溶解焓 −17.06 kJ/mol、log Ksp = −5.20；CaOH⁺ log K = 1.22、k₂ = 16.6 mol m⁻³ s⁻¹（“In the absence of any data”，试算选定）、ΔH = −2.16（假设）；NaOH⁰ log K = −0.18；CaSO₄⁰ log K = 2.44；钙矾石 log Ksp = −45.09、ΔH ≈ 204.5 kJ/mol。成核只有定性描述（C-S-H 在 C₃S 上能垒设得足够低；CH、钙矾石不择优）。

---

## 4. Bullard, Scherer, Thomas 2015（CCR 74:26）——参数的原始出处

HydratiCA + 一个以 HydratiCA 的 β_CSH(t) 为输入的“广义边界成核生长（BNG）模型”。**2018 Table 2、3 的大部分数值出自这里。**

### 4.1 算例设置

λ = 1 μm；**单个 ~6 μm 的立方颗粒放在 10 μm 的立方盒子里**（体系 1000 μm³，即 10³ 个格点；颗粒 A = 218 μm²、V = 262 μm³，O_B^V = 0.22 μm⁻¹）；w/c = 0.90；模拟 25 h。**温度全文未说明**；**ξ、τ 未给**；是否使用活度系数未说明（估算界面能时分别用了理想与 EDH 两种）。

### 4.2 Table 1（材料）

| 组分 | Vm (10⁻⁵ m³/mol) | M (kg/mol) | σ/σ₀ | D (10⁻⁹ m²/s) | η | φ_max |
|---|---|---|---|---|---|---|
| H₂O | 18.1 | 0.01802 | 1.0 | | | |
| C₃S | 72.4 | 0.22833 | 0.0 | | | |
| CSH(I) = **CSH₄** | 99.0 | 0.18823 | 0.01 | | **0.9** | **0.2** |
| CSH(II) = **C₂SH₄** | 116.0 | 0.24430 | 0.05 | | **0.5** | **1.0** |
| Ca(OH)₂ | 33.1 | 0.07409 | 0.0 | | | |
| Ca²⁺ / CaOH⁺ / H₂SiO₄²⁻ / H₃SiO₄⁻ / OH⁻ | | 0.04008 / 0.05709 / 0.09410 / 0.09510 / 0.01700 | | 0.79 / 0.71 / 0.70 / 0.70 / 5.28 | | |

端元的 Vm 由 C₁.₇SH₄（2050 kg/m³、111 cm³/mol、31% 凝胶孔）加减 CaO（16.8 cm³/mol）得到；式单位体积 Ω(CSH(I)) = 1.68×10⁻²⁸、Ω(CSH(II)) = 1.92×10⁻²⁸ m³。

### 4.3 Table 2（反应）

| 反应 | k₊ (μmol m⁻ⁿ s⁻¹) | ln K | ΔH (kJ/mol) | I_B⁰ (m⁻ⁿ s⁻¹) | q (K³) |
|---|---|---|---|---|---|
| C₃S + 4H₂O ⇌ 3Ca²⁺ + H₃SiO₄⁻ + 5OH⁻ | **125.3** | **−41.10** | −137 | — | — |
| CSH(I) ⇌ Ca²⁺ + H₃SiO₄⁻ + OH⁻ + 4H₂O | **0.003** | −22.62 | 20 | 1.1×10²⁷ ᵇ | 2.5×10¹⁰ ᵇ |
| CSH(II) ⇌ 2Ca²⁺ + H₃SiO₄⁻ + 3OH⁻ + 3H₂O | **0.003** | −34.54 | 20 | 7.3×10²⁶ ᵇ | 2.0×10¹⁰ ᵇ |
| Ca(OH)₂ ⇌ Ca²⁺ + 2OH⁻ | 7.2 | −11.97 | −17 | 4.0×10³⁶ ᶜ | 2.5×10⁹ ᶜ |
| CaOH⁺ ⇌ Ca²⁺ + OH⁻ | 6×10⁵ | −2.81 | −22 | | |
| H₃SiO₄⁻ + OH⁻ ⇌ H₂SiO₄²⁻ + H₂O | 1.5×10⁷ | 1.91 | −22 | | |

n = 2（异相）/ 3（均相）；ᵇ 在 C₃S 上异相成核；ᶜ **在溶液中均相成核**。[推算] K = e^(lnK)：C₃S 1.41×10⁻¹⁸、CSH(I) 1.50×10⁻¹⁰、CSH(II) 1.00×10⁻¹⁵、CH 6.33×10⁻⁶。

### 4.4 速率律与参数来源

**C₃S 溶解（Eq. 2，p. 28）**
```
dN(C3S)/dt = − k(C3S) · A_eff · [ 1 − exp( − ( (lnK − lnQ) / C1 )^r ) ]        C1 = 21.05, r = 3.73
(6)  Q = {Ca²⁺}³ {H₃SiO₄⁻} {OH⁻}⁵          (a(H2O) = 1)
```
- 指数 r 作用在 (lnK − lnQ)/C₁ 上（在 exp 内部）。
- k = 125.3 μmol m⁻² s⁻¹、C₁、r：对 Nicoleau 等 2013（CCR 47:14）“纯溶解”测量的最小二乘。
- **lnK = −41.10 是“表观”平衡常数**（速率消失处的 IAP），= −50.7（Nicoleau 的反应 C₃S + 5H₂O ⇌ 3Ca²⁺ + H₄SiO₄ + 6OH⁻）+ 9.6（硅酸质子化，WATEQ4F）。真平衡常数 “ln K ~ 0”，“对溶解动力学几乎没有影响”。
- **除 Q 之外没有任何对 [Ca²⁺]、[OH⁻]、pH 的显式依赖。**
- 远离平衡时（lnQ ≲ −70）速率为平台 ~123–128；[推算] 半平台在 lnQ ≈ −60。
- β > 1 时分数次幂无定义，实现时须把速率截为 0（C₃S 不考虑沉淀）——论文未说明。

Nicoleau 2013 的 C₃S 溶解数据（Fig. 1，按 Eq. 6 的 lnQ 换算；μmol m⁻² s⁻¹；读图 ±1–2%）——亲和律实现的直接检验目标：
```
lnQ :  -45.23 -49.93 -50.62 -51.15 -51.60 -53.50 -54.03 -54.18 -55.85 -57.21
rate:    0.3    5.9    8.7    9.1    6.9    8.4   17.9   10.6   20.7   46.8
lnQ :  -57.44 -58.20 -58.66 -63.59 -66.39 -67.60 -73.14 -76.40 -87.55
rate:   45.2   27.3   36.7   67.2  113.7  113.7  122.8  118.7  127.9
```
[推算] 用印刷常数在 lnQ ≤ −60 时复现图中曲线到 ~8%，但陡峭段偏差 1–2 个 lnQ 单位。

**遮挡（Eq. 8）**
```
A_eff / A = 1 − η · min( 1, ( φ_CSH / φ_max )^(2/3) )
```
“Moderate”（采用值，= Table 1）：CSH(I) η = 0.9、φ_max = 0.2；CSH(II) η = 0.5、φ_max = 1.0。Table 3 另列 Zero（0, 0）与 High（0.999, 0.1）。**来源：“chosen to provide reasonable fits to a wide range of experimental measurements of C3S hydration rates and pore solution compositions”**——拟合值，非实测。接触角小或沿表面二维生长的相 φ_max 小。

**生长**：论文只给 k₊ 与 lnK，净速率为初等形式（Eq. 7）：[推算] 沉淀速率 = k₊·A·(β − 1)，即**线性**；k₊ = 0.003 μmol m⁻² s⁻¹（C-S-H 两端元）、7.2（CH）——均为假设值，无出处。

**成核（Eq. 9–12，p. 28–30）**
```
(9)   I_het  = ( n_S · D / a² ) · exp( − q / ln²β )
(10)  q = 16π γ_CL Ω² f(θ) / ( 3 kB³ T³ )        ← 印刷为 γ 的一次方（应为 γ³，见 4.7）
(11)  f(θ) = [2 + cos θ] · sin⁴(θ/2)
(12)  I_B^het = I_B⁰ · exp( − q / ln²β ) ,   I_B⁰ = D / Ω^(4/3)
```
C-S-H 在 C₃S 上异相成核；**CH 在溶液中均相成核**。界面能由溶解度估算（Eq. 13，Söhnel 1982）：γ_CL ≈ −16·log₁₀(c_eq/c°_eq) + 42.2 → CSH(I) 94.6（理想）/ 93.9（EDH）mJ/m²，CSH(II) 87.6 / 85.9 mJ/m²。**接触角 θ、W*、CH 的 γ 与 Ω 均未给。**

### 4.5 机理结论

- “the solution remains significantly undersaturated with respect to C3S yet significantly supersaturated with respect to … (C–S–H)” → “neither can be considered the sole rate-controlling process”。
- **速率峰的成因**：“The C3S dissolution rate is decreasing after the rate peak … despite the fact that the thermodynamic driving force for its dissolution continues to increase. Therefore, the reduction in dissolution rate must be due to … an increase in the fraction of C3S surface obscured from the solution by C–S–H.”——不是颗粒间产物的搭接，也不是扩散控制。
- “β_CSH ≈ 15 at the rate peak”；颗粒在速率峰时只被覆盖约 50%。
- 介稳层与蚀坑机理的取舍：“HydratiCA cannot, by itself, assess the relative merits of these two theories”；本文用蚀坑型溶解律，因为 Nicoleau 的数据是在 “so dilute that formation of a metastable hydrate layer is improbable” 的悬浮液中得到的。
- 与实验的定量对比只有 Fig. 1（溶解数据）；水化速率与孔溶液组成的吻合是引文献（2008、2010），没有量热/QXRD/NMR 对比图。

### 4.6 2015 对“2008 式介稳层”的回顾（p. 27）——半定量，无具体数值

> “The main differences between the assumed metastable and stable forms of C–S–H are (1) metastable C–S–H forms on C3S surfaces much as an adsorbed layer would, **without requiring a nucleation step**; (2) the compounds making up the metastable form each have solubility products that are **about 100 times greater** than their stable counterparts; and (3) the metastable forms are assumed to be **about 1000 times more effective** … at restricting the access of C3S to water.”

这是关于 2008 介稳层模型唯一的多作者表述：它是一个**外加的、类似吸附的层**（不是从溶液成核沉淀出来的），溶解度高 ~100 倍，对水的阻挡强 ~1000 倍（与 2010 B&F Table II 的传递因子 10⁻⁴ 对 0.01/0.05 一致）。

### 4.7 可作基准的结果（Moderate；读图）

| 量 | 值 |
|---|---|
| β 的早期峰（0.073 h） | β_CSH(I) ≈ 158、β_CSH(II) ≈ 125；**C-S-H 在峰值稍前成核** |
| β_C3S | 始终 0.03–0.46（远未饱和） |
| CH 成核 | **≈ 1.6 h**（三条曲线同时出现尖峰） |
| 速率峰 | **≈ 5–5.7 h**，dα/dt ≈ 0.0124 h⁻¹（Fig. 4 图注写 3.5 h，与其他图不一致） |
| α | 0.006（2.2 h）、0.013（3.2 h）、0.049（6.1 h）、0.083（9.1 h）、0.103（11.1 h）、0.144（15 h）、0.193（21 h）、0.214（24 h） |
| 成核密度 | HydratiCA **≈ 11.3 μm⁻²**；BNG 拟合 14.7 μm⁻²（β 相关生长）或 155 μm⁻²（常速率） |
| 生长速率 | 峰附近 G₂ ≈ 0.0125 μm/h（BNG 0.014） |
| 覆盖 | 速率峰时 ~50%；10 h 时 80%（平均厚 0.35 μm）；24 h 时 0.57 μm。有效面积损失 1 − A_eff/A₀：0.16（3.5 h）、0.30（5.7 h）、0.49（10 h）、0.76（23 h） |
| Zero / High 遮挡 | α(20 h) ≈ 0.26（Zero，线性 0.0155 h⁻¹）；α(24 h) ≈ 0.098（High） |

### 4.8 论文自身的问题（实现时注意）

Eq. 5 印成 5H₂O（Table 2 为平衡的 4H₂O）；Table 2 把 CaOH⁺ 解离印成 “Ca⁺”；Eq. 10 的 γ 应为 γ³，按印刷式算不出 Table 2 的 q（差 ~4×10⁴ 倍）；I_B⁰ 不严格等于 Table 1 的 D/Ω^(4/3)（差 7–10 倍，见 §10）；n_S 与 N_S 两个量用了几乎相同的符号；化学收缩的单位印成 kg m⁻³（应为 m³ kg⁻¹）；颗粒的 A 与 V 不自洽；速率峰时刻 3.5 h / 5–5.7 h 不一致；Fig. 9 的 (a)(b) 正文与图注互换。

---

## 5. Bullard & Scherer 2016（JACS 99:4137）——C-S-H 理想固溶体

- 零混合焓的两端元固溶体：每个端元 k 的饱和度 β_k = Q_k/K_k，总饱和度 β_Tot = Σβ_k，**最有利组成 x̄_k = β_k/β_Tot**，生长驱动力取 β_Tot。
- Q_k = {Ca²⁺}^α {H₃SiO₄⁻} {OH⁻}^(2α−1)（α = 端元的 Ca/Si）；络合常数 K_Ca = 16.6、K_Si = 6.76。
- 端元由溶解度曲线回归：Curve A 拟合例如 (α₁, α₂) = (0.90, 1.96)；2018 采用 **Curve B**（Jennings；Chen 2004 精修）→ C₂S₃H₁₂（α = 2/3）与 C₅S₃H₁₂（α = 5/3）。

---

## 6. Bullard, Hagedorn, Ley, Hu, Griffin, Terrill 2018（JACS 101:1453）——参数全集

### 6.1 算例设置

- 实验：三斜 C₃S 粉末若干颗粒（共 ~1.57 ng）挂在钨针尖，10 μL 溶液，针侧另粘 2 mg C₃S，**w/c = 5.0**，25 °C，**15 mmol/L CH 溶液**；nCT 分辨率 15.6 nm。
- 模拟：λ = 1 μm，**51 × 51 × 37**；四个竖直面周期、上下非周期、针尖下方加一层 C₃S；溶液**完全混合**（1 s 扩散 50 μm）；模拟 7 h。
- 时间步：“simulating diffusion or advection by HydratiCA … requires exceedingly small time steps on the order of **10⁻⁵ s**”，该算例若用随机游走约需 3 个月，故不可行。

### 6.2 Table 2（组分性质；除注明外取自 2015）

| 组分 | Vm (10⁻⁶ m³/mol) | M (kg/mol) | σ/σ₀ | D (10⁻⁹ m²/s) | η | φ_max |
|---|---|---|---|---|---|---|
| H₂O | 18.1 | 0.01802 | 1.0 | | | |
| C₃S | 72.4 | 0.22833 | 0.0 | | | |
| C₂S₃H₁₂ | 633.6 | 0.5086 | **0.7** | | **0.75** | **0.2** |
| C₅S₃H₁₂ | 747.2 | 0.6768 | **0.7** | | **0.50** | **1.0** |
| Ca(OH)₂ | 33.1 | 0.07409 | 0.0 | | | |
| Ca²⁺ | | 0.04008 | | 0.79 | | |
| CaOH⁺ | | 0.05709 | | 0.71 | | |
| H₂SiO₄²⁻ | | 0.09410 | | 0.70 | | |
| H₃SiO₄⁻ | | 0.09510 | | 0.70 | | |
| OH⁻ | | 0.01700 | | 5.28 | | |

η(C₂S₃H₁₂) 的表注：“Reduced from 0.9 based on more simulation studies conducted after Reference [36] at different lattice spacings”（2015 用 0.9）。

### 6.3 Table 3（反应）

| 反应 | k₊ (μmol m⁻ⁿ s⁻¹) | ln K | I₀B (m⁻ⁿ s⁻¹) | q (K³) |
|---|---|---|---|---|
| C₃S + 4H₂O ⇌ 3Ca²⁺ + H₃SiO₄⁻ + 5OH⁻ | **112.5** | **−39.0** | | |
| C₂S₃H₁₂ ⇌ 2Ca²⁺ + 3H₃SiO₄⁻ + OH⁻ + 7H₂O | 1.5×10⁻⁷ | −37.43 | 1.1×10²⁷ ᶜ | 2.0×10⁹ ᶜ |
| C₅S₃H₁₂ ⇌ 5Ca²⁺ + 3H₃SiO₄⁻ + 7OH⁻ + 4H₂O | 1.5×10⁻⁷ | −80.43 | 7.3×10²⁶ ᶜ | 1.7×10¹⁰ ᶜ |
| Ca(OH)₂ ⇌ Ca²⁺ + 2OH⁻ | 7.2 | −11.97 | 7.35×10²⁶ ᵈ | 2.5×10⁹ ᵈ |
| CaOH⁺ ⇌ Ca²⁺ + OH⁻ | 6×10⁵ | −2.81 | | |
| H₃SiO₄⁻ + OH⁻ ⇌ H₂SiO₄²⁻ + H₂O | 1.5×10⁷ | 1.91 | | |

n = 2（异相）/ 3（均相）；ᶜ 在 C₃S 上异相成核，ᵈ **在 C-S-H 上异相成核**。单位核对：CH 的 −11.97 = −5.20 × 2.3026 ✓，即 **lnK 以 mol/L 的幂为基准**。

### 6.4 速率律

```
(3)  C₃S 溶解   dN/dt = −k·A_eff·(1 − exp[−((lnK − lnQ)/s)^r])      s = 20.05, r = 3.73   （s 即 2015 的 C1）
(4)  Q = {Ca²⁺}³{H₃SiO₄⁻}{OH⁻}⁵{H₂O}⁴         水的活度 = 摩尔分数（2015 取 1）
(6)  遮挡       A_eff/A = 1 − η·min(1, φ_CSH/φ_max)^(2/3)              （同 2015）
(7)  成核       I_het = I₀B·Θ_VB·exp[−q/ln²β]        I₀B = D/Ω^(4/3)，Θ_VB = 单位体积内可供成核的 C₃S 面积
(8)  q = 16π γ_CL³ Ω² f(θ)/(3 kB³ T³)      (9)  f(θ) = [2 + cos θ]·sin⁴(θ/2)
(10) C-S-H 生长 dN/dt = k_CSH·A_CSH·(β_Tot − 1)³      两端元同一 k_CSH      ← 立方（2015 为线性）
```
- 2015 回归 k = 125、lnK = −41.1、s = 21.05；2018 为更符合 7 h 体积改为 112.5 / −39.0 / 20.05。r,s → 1 时退化为初等反应律 (1 − Q/K)。
- 界面能：C-S-H(I) 84.0、C-S-H(II) 77.6 mJ/m²（Söhnel 关系估算，针对 2016 的端元；2015 的 CSH₄/C₂SH₄ 是 94.6/87.6）。
- 溶液反应的 k：选得足够大，使偏离络合平衡 0.1 s 内消除到 1% 以内。

### 6.5 参数的来源（2018 自述）

| 参数 | 来源 |
|---|---|
| C₃S 的 k、lnK、s、r | Nicoleau, Nonat, Perrey, *The di- and tricalcium silicate dissolutions*, CCR 2013, 47:14 的“纯溶解”测量 |
| C-S-H 端元组成与 lnK | 2016 固溶体模型对 Chen 2004（Curve B）溶解度数据的最小二乘 |
| C-S-H 的 Vm | 由其他 C-S-H 组成的 Vm 线性外推，含 70% 团簇间孔隙（另每 SiO₂ 2.2 个单位式的吸附水） |
| C-S-H 生长律与 k_CSH | 与 Scherer & Bellmann, *Kinetic analysis of C-S-H growth*, CCR 2016（方解石上生长）最吻合；“取得与 2015 大致相同的成核与生长速率” |
| η、φ_max | 2015；η(C-S-H(I)) 由 0.9 下调到 0.75 |
| CH 的 K | Nagra/PSI TDB 01/01 |
| CH 的 k | Tadros, Skalny, Kalyoncu, JCIS 1976, 55:20（唯一的悬浮液浓度变化报告） |
| C-S-H 成核 | Turnbull 1950 + Söhnel 1982 |

### 6.6 可作基准的结果

- C-S-H 在 C₃S 上快速成核，< 60 s 内耗尽成核驱动力，**最终成核密度 6 μm⁻²**；CH 约 **17 min** 后在 C-S-H 上成核、持续 5 min，共 **104 个晶核**，随后合并成 1–2 个大 domain。
- Table 4（7 h，pmol）：nCT 测得 C₃S 溶解 1.46 ± 0.50；模拟 C₃S −1.326、C-S-H +1.957（比测量多 15%）、CH +7.950（比测量少 43%），均在测量不确定度内。7 h 模拟体积：C-S-H 1248 μm³、CH 265 μm³；nCT 观测产物总体积 2729 μm³。Ca/Si（x）= 1.667。
- 作者承认的局限：“HydratiCA currently assumes that all solids grow as densely as possible … not realistic, at least not for C−S−H”（实验产物区约 70% 为包裹孔隙）；“A more complete sensitivity analysis is a subject for future work.”

---

## 7. 2015 → 2018 改了什么

| 量 | 2015 | 2018 |
|---|---|---|
| C₃S：k、lnK、s | 125.3、−41.10、21.05 | 112.5、−39.0、20.05 |
| C-S-H 端元 | CSH₄、C₂SH₄（Vm 99、116 cm³/mol） | C₂S₃H₁₂、C₅S₃H₁₂（Vm 633.6、747.2，含 70% 团簇间孔隙） |
| C-S-H lnK | −22.62、−34.54 | −37.43、−80.43 |
| C-S-H 组成的决定 | 两端元的相对沉淀速率 | 固溶体 x̄_k = β_k/β_Tot |
| C-S-H 生长律 | 线性 (β − 1)，k = 0.003 μmol m⁻² s⁻¹ | 立方 (β_Tot − 1)³，k = 1.5×10⁻⁷ μmol m⁻² s⁻¹ |
| C-S-H 的 σ/σ₀ | 0.01 / 0.05 | 0.7 |
| η（I 端元） | 0.9 | 0.75 |
| q | 2.5×10¹⁰ / 2.0×10¹⁰ | 2.0×10⁹ / 1.7×10¹⁰ |
| CH 成核 | 均相，I_B⁰ = 4.0×10³⁶ m⁻³ s⁻¹ | 在 C-S-H 上异相，I₀B = 7.35×10²⁶ m⁻² s⁻¹ |
| 几何 | 一个 6 μm 立方在 10 μm 盒内，w/c 0.9，25 h | 51×51×37，w/c 5，CH 溶液，7 h |

I₀B（C-S-H）与 CH 的 q、k、K 以及全部离子性质两篇相同。

---

## 8. 同一个量在各篇论文中的取值（作者自己改了多少次）

| 量 | 2008 | 2010 B&F（A–C / D–E） | 2010 并行 | 2015 | 2018 |
|---|---|---|---|---|---|
| C₃S 溶解 k₊ | 1.0×10⁻⁵ ×两个未发表的减慢因子 | 5.2×10⁻⁷ / 2.5×10⁻⁷ | 5.2×10⁻⁷（“假设”） | **125.3 μmol m⁻² s⁻¹**（亲和律） | 112.5 |
| C₃S log K | −1.52 | −17.0 / −9.16 | −17.0 | lnK −41.10（log −17.85） | lnK −39.0（log −16.9） |
| 抑制机理 | C-S-H(m) 层 + [Ca][OH] | 位点失活 / 钝化层 | — | 亲和律 + 遮挡律 | 同 |
| C-S-H 端元 | C₃S₂H₃(m)、CSH₄(I)、C₂SH₅(II) | CSH₃(β)、C₂SH₅(γ)（+介稳） | (I)、(II) | CSH₄、C₂SH₄ | C₂S₃H₁₂、C₅S₃H₁₂ |
| C-S-H log K | +2.86、−6.92、−11.84 | −7.52、−12.96 | −7.52、−12.96 | −9.82、−15.00 | −16.26、−34.93 |
| C-S-H 传递因子（σ/σ₀） | 0.01 / 0.01 / 0.75 | 0.01 / 0.05 / 10⁻⁴ | — | 0.01 / 0.05 | 0.7 |
| C-S-H 生长 | 质量作用逆反应 | 同 | 同 | 线性 (β − 1) | (β_Tot − 1)³ |
| CH：k₊，log K | 3.23×10⁻⁵，−4.37 | 7.19×10⁻⁶，−5.20 | 7.2×10⁻⁶，−5.2 | 7.2，−5.20 | 同 |
| CH 成核 | 未给 | 未给 | 未给 | 均相，q = 2.5×10⁹ | 在 C-S-H 上异相，q = 2.5×10⁹ |
| 硅物种 | H₂SiO₄²⁻ | H₂SiO₄²⁻ | H₂SiO₄²⁻ | H₃SiO₄⁻ + H₂SiO₄²⁻ | 同 |
| 均相反应 | 无 | CaOH⁺ | CaOH⁺、CaSO₄⁰、NaOH⁰ | CaOH⁺、硅酸质子化 | 同 |

（log K = lnK/2.3026：2015 的 −22.62 → −9.82、−34.54 → −15.00；2018 的 −37.43 → −16.26、−80.43 → −34.93。）

---

## 9. 数值参数汇总（ξ、τ、λ、格子）

| 论文 | λ | 格子 | τ | ξ |
|---|---|---|---|---|
| 2008 | 1 μm | 4×4×24 | 未给；[推算] ≤ 1.9×10⁻⁴ s | 未给 |
| 2010 B&F | 1 μm | 未给（~200 格点 [推算]） | 未给 | 未给（分辨率 μmol/L ⇒ ~10²¹ cell/mol [推算]） |
| 2010 并行 | 1 μm | ≤ 1000（旧算例）；100³（并行测试） | 未给 | 未给 |
| 2015 | 1 μm | 一个 6 μm 立方在 10 μm 盒内（10³ 格点） | 未给 | 未给 |
| 2018 | 1 μm | 51×51×37 | 随机游走 ~10⁻⁵ s（未采用）；混合模式未给 | 未给 |

结论：**ξ 和 τ 从未发表**；可确定的是 λ = 1 μm，早期算例只有几百到一千个格点，2018 起用完全混合溶液回避 10⁻⁵ s 的步长限制（本项目 E3 的 mean 模式与此一致）。

---

## 10. [推算] 量级核对（本项目计算，非论文原文；`python -m hydratica.param_check_2015_2018`）

活度用本项目的 EDH + Kielland 模型；Ca 22、OH 44 mmol/L 时 I = 0.066 mol/L，γ(Ca²⁺) = 0.449、γ(OH⁻) = 0.792，68% 的硅为 H₃SiO₄⁻。

1. **亲和律如何产生诱导期**（2018 常数）：溶解速率/k 随总硅浓度的变化为 200 μM → 5×10⁻⁶，50 μM → 2.4×10⁻⁴，10 μM → 1.9×10⁻³，1 μM → 1.1×10⁻²，0.1 μM → 3.8×10⁻²（Si → 0 时为 1）。即只要溶液里有微量硅，溶解速率就只有纯水值的 10⁻⁵–10⁻³：诱导期 = Ca、OH、Si 升高使 Q 逼近 K、速率按 ((lnK − lnQ)/s)^r 骤降；加速期 = C-S-H 生长压低 Si、CH 固定 Ca。不需要 C-S-H(m) 层。**2015 常数下**：50 μM 时 Q/K = 0.95、速率 ≈ 0（表观平衡在 Si ≈ 48 μM）；10 μM → 7.6×10⁻⁵；1 μM → 2.0×10⁻³。
2. **活度系数必不可少**：同一组成若取理想活度，lnQ = −37.2 > lnK（Q/K = 5.9），C₃S 根本不溶解。
3. **C-S-H 的平衡硅浓度**（2018 端元，β_II = 1）：总硅 ≈ 23 μM（Ca 22/OH 44 mM）或 ≈ 72 μM（Ca 15/OH 30 mM，即 15 mmol/L CH 溶液）；不计活度则只有 ~2.5 μM。硅 < 0.74 mM 时 β_I < 4（C-S-H(I) 不饱和），故产物几乎是纯 C-S-H(II)——与论文的 x = 1.667 一致。**2015 端元的溶解度低得多**：β = 1 对应总硅 0.4 μM（CSH(II)）/ 0.8 μM（CSH(I)）。
4. **两条生长律**（mol m⁻² s⁻¹）：2015 k(β−1) 与 2018 k(β−1)³ 在 β ≈ 142 相等（正是早期 β 峰值的量级）；β = 15 时 2018 的低 100 倍，β = 60 时低 5.7 倍，β = 300 时高 4.5 倍。即“大致相同的生长速率”只在早期高过饱和下成立。
5. **q 不是由接触角推出的**：取标准形式 q = 16πγ³Ω²f(θ)/(3kB³) [K³]、指数 exp[−q/(T³ ln²β)]，表值反推的接触角为 **2015：61° / 56°；2018：13° / 22°**。同一组作者、同一种异相成核，隐含的接触角差了 3–4 倍——q 实际上是按所需成核速率调出来的拟合参数。（THAMES 输入文件用 30°；若取 30°，q 应为 2.0×10⁹ / 2.0×10⁹（2015 端元）或 5.4×10¹⁰ / 5.9×10¹⁰（2018 端元）。）论文若把 T³ 写进 q 的定义则 q 无量纲，那样势垒大到永远不能成核，故以表头的 K³ 为准。CH 的 γ 未给：q = 2.5×10⁹ 对应 θ = 0° 时 γ ≈ 35 mJ/m²。
6. **I₀B 与 D/Ω^(4/3) 不严格一致**：2018 端元按 Ca²⁺/H₃SiO₄⁻ 的 D 算得 7.4/6.5×10²⁶ 与 5.9/5.3×10²⁶（表值 1.1×10²⁷、7.3×10²⁶，差 1.1–1.7 倍）；CH 算得 3.8×10²⁸–2.5×10²⁹（表值 7.35×10²⁶，差 50–350 倍）；2015 端元算得 7–9×10²⁷（表值小 7–10 倍）。→ **实现时直接用表值。**
7. **成核阈值**：取 I₀B·Θ_VB ≈ 10³³ m⁻³ s⁻¹（Θ_VB ~ 10⁶ m⁻¹）、体系 ~10⁻¹⁶ m³、每秒 1 个晶核为阈值：2018 常数下 C-S-H(I) 需 β_I ≳ 4、C-S-H(II) ≳ 58、CH ≳ 5（β_II = 58 对应总硅 ≈ 90 μM）；**2015 常数下 β_I ≳ 135、β_II ≳ 82——恰在 2015 模拟的 β 峰值（158 / 125）之下，即“峰值稍前成核”，自洽。** 本项目 E3 选取的阈值 20 / 8 / 2.5 与之同量级到差一个量级。阈值依赖 Θ_VB 与体系大小，不是材料的常数。

---

## 11. 对本项目的含义

1. **T13（[Ca][OH] 减慢项）不应再自拟正则化形式**。作者自己放弃了这一项；已发表的替代机理是亲和律 + 遮挡律，参数齐全且有实验出处。定量 C₃S 算例应新增算例，而不是修补 2008 算例。
2. **先做 2015、再做 2018**（路线图中记为 **E3b**，待确认）。2015 的参数集离现有引擎最近：两个 C-S-H 端元 + 线性沉淀、CH、CaOH⁺、硅酸质子化都已有；需要新增的只有 (a) C₃S 的亲和律（非初等速率，依赖 lnQ，β ≥ 1 时截为 0）、(b) 遮挡律 A_eff/A（替代 `diss_modifier`）、(c) 按 CNT 的成核速率（I₀B、q 取表值，替代 k₀/SI 阈值/p_nuc）。几何只有 10³ 个格点，很快。2018 还需要固溶体（β_Tot、x̄_k）与立方生长律、非周期边界。
3. **T14（成核参数为选取值）**：2015/2018 机理的成核参数已发表。2008 机理的成核参数永远缺失，但介稳层的**数量**受 Fig. 7 约束（体积分数 1.4–1.75×10⁻⁴、1.5 nm 厚、100–300 min 溶完）、其性质受 2015 的回顾约束（§4.6）；E3 的 `G_COAT = 0.10` 比之大两个数量级。
4. **E3 的对照目标应更正**：E3 的几何（8 μm 球、L/S 0.6）对应 2008 的 Fig. 10——诱导期 ~100 min、加速段 100–200 min、**α(600 min) ≈ 0.27**；本项目 α(30 min) = 0.07、α(90 min) = 0.62、α(3 h) = 0.99。差距比“快 ~5 倍”更大：本项目几乎没有诱导期，且 3 h 就完成，而论文 10 h 只到 0.27。
5. **实现时必须用活度系数**（§10 第 2 条），且用 2015 的参数时 EDH+Kielland 的离子尺寸参数要与论文一致（H₃SiO₄⁻ 的取值论文未给）。
6. **可直接引用的基准**：2015——CH 1.6 h 成核、速率峰 5–5.7 h（0.0124 h⁻¹）、α(10 h) ≈ 0.10、α(24 h) ≈ 0.21、成核密度 11.3 μm⁻²、Fig. 1 的 19 个溶解数据点；2018——成核密度 6 μm⁻²、CH 17 min 成核、104 个 CH 晶核、Table 4；2010 B&F——算例 A–E 的 α(t)；2008——Fig. 4、10。

**E3b 的结果（2026-12-23，`hydratica/c3s_case_2015.py`）**：按本节第 2 条实现了 2015 参数集。α(10 h) = 0.097、α(24 h) = 0.212（论文读图 ~0.10、~0.21），速率峰 0.0123 h⁻¹ 在 4.6 h（论文 0.0124 h⁻¹，5–5.7 h），β_C3S 0.02–0.12 而 β_CSH 4–10——与论文的机理结论一致。不一致的三处：CH 0.47 h 成核（论文 ~1.6 h）、加速期偏早（2–6 h 的 α 比论文读图高 0.008–0.017）、产物只有 C-S-H(I)（第 19 条的格点表示差异所致）。实现过程中修正了 mean 模式沉淀 ODE 的三处偏差（需求对限制反应物的级数、子步内需求与事件数的求值点不一致、一级解析解在成核悬崖之下的溢出），详见 `ARCHITECTURE.md` §5 与 `PROGRESS.md` §3。

---

## 12. 勘误与更正

**论文的**
- 2008 p. 2088 印作 “about 3.” + 上标 “25”，中间缺失（所有版本相同）；Table II 表注 “volume function”（应为 fraction）；脚注 ᶻ 的 “Table 1” 指 Table II；Fig. 10 图注 L/S = 0.59 与正文 0.6 不一致；C-S-H(m) 的 V_m = 100.0 与 M/ρ = 195.7 不符（差一半，似按半个式单位计），C-S-H(II) 的 161.2 与 M/ρ = 141.8 不符。
- 2010 B&F：正文说 D–E 的 C-S-H 溶解度“作了修改”，但 Table III、IV 相同；k₊(δ) 式量纲不自洽；CSH₃/C₂SH₅ 的溶解反应要按 CaSiO₃·4H₂O / Ca₂SiO₄·7H₂O 才水量平衡；C-S-H 的 ρ 与 ν̄ 互不自洽。
- 2015：见 §4.8。

**本项目的（本次更正）**
- `文献索引.md` 中 Bullard & Flatt 2010 的期刊由 CCR 更正为 JACS 93:1894。
- 此前认为“2008 未给格距与格子尺寸”——实际给了（4×4×24，λ = 1 μm）。
- PROGRESS / ARCHITECTURE 中“论文 ~10 h”的说法改为 Fig. 10 的具体基准（见 §11 第 4 条）。
- T14 的“若找到 2008 的补充材料则替换”——确认不存在补充材料。

**PDF 可读性**：仓库里的 2008 PDF 是原始的 `multipart/form-data` 包（`%PDF` 前有 124 字节包头），pdfplumber/pdfminer 拒绝打开，PyMuPDF/pypdf 能自动修复；负号是无 Unicode 映射的字形，所有文本提取工具都会丢掉。2010 B&F 的文本层把 μ 读成 m、λ 读成 l；2015 的文本层把公式压平（指数位置丢失）。NIST 的 2008 干净副本：tsapps.nist.gov `pub_id=900110`（文本层逐字相同）。
