# P3 路线图：可微智能增广三维面元求解器（亚声速可压缩、黏性与失速）

> **模块定位与生产基线**：本模块（`panel/neural/`）**独立于白盒 Track 1 / Track 2**（唯一定义表见 [docs/README.md](README.md)），统一正 y 半模、整机参考量，**训练与制标基线锁死 Track 1 固定尾迹**，唯一现役特征契约 `feature_version="v5"`（`FEATURE_SCHEMA_V5`，`(16, 15, 3)`，5 通道 `PanelOutlet(cp, u_e, phi)`）。Track 2 自由尾迹独立研发。训练使用已核验的现成数据，暂停新增 RANS 求解。进度见 [STATUS](../STATUS.md)，证据见[多翼复审](../verification/neural/README.md#rans-coverage)。
> **前置基线**：P1 自由尾迹闭环、P2-Polar、P2-1 亚声速 3D Göthert 压缩性与 P2-Prop 物理审计 #1–#8 已全部验收（见 [STATUS.md](../STATUS.md)）。  
> **理论依据**：[Literature-Vault 势流与可微伴随技术路线综述](file:///D:/Literature-Vault/Literature/04-势流与可微伴随/智能增广势流与面元求解器技术路线综述.md)（APHYNITY、No-Token Transolver / ANO、B-GNN、PG-RANS-GNN、VortexNet、SATO、NeuralFoil）。

---

## 一、定位、物理范围与核心指标

**工程评价**：求解器按[白盒验证](VALIDATION.md)评判。修正头看独立高保真对照；快代理按 §8.2 Phase 3，比同一修正头下替代真实 DPanel 后的额外误差、形状梯度方向和端到端成本。训练折内拟合不等于未见几何精度。

**核心目标**：在 DPanel 可微固定尾迹求解器基础上，以公开三维 RANS 与风洞数据为监督，构建支持**亚声速非线性可压缩（无激波）+ 黏性摩阻 + 大迎角失速**的物理-AI 混合气动求解与代理体系，输出**RANS 级别表面场 $(C_p, \mathbf{C}_f)$、整机气动力矩 $(C_L, C_D, C_{M,y})$ 及全几何敏感性 $\partial/\partial\mathbf{X}$**，并可直接作为上游生成式飞行器设计模型（如 `GRASS-plane`）的高速可微气动评价器。

### 固定尾迹为 RANS 提供什么

开桨与关桨复用几何和壁面算子，不复用解。开桨必须将实际盘参数传给同一求解入口，保存同次求解的机体压力、速度、势、载荷、盘场和反馈状态。旧的无盘教师后贴盘场不能入训。开关对照明确声明 `panel_mach=0`，保留 RANS 的真实 `mach`，二者不可混称为可压缩桨翼求解。新配对默认双向，给定推力、功率时仍维持指定载荷；旧清单显式单向时保留其设定。几何梯度冻结工作点，包含盘场对壁面采样位置的变化。v5 盘场来自求解器，快速推理不能假设已免费得到双向入流。

白盒给出一个全机耦合的无黏近似，稀疏高保真数据用于学习偏离这个近似的部分。训练时它也是快代理的教师；部署快模式时由代理输出同义场，再走相同派生层与修正头。白盒的可重复偏差可以尝试学习，随重网格跳变的假信号会同时污染两个模型。优先保留以下信息：

| 信息 | 下游实际用途 | 优先检查 |
|---|---|---|
| 表面压力分布 `cp` | 修正压力的起点，亦派生压力恢复、顺流与横流梯度 | 上下表面压差、展向载荷和作用位置、吸力及恢复区；不能只看整机抵消后的积分 |
| 切向外流速度 `u_e` | 流向、横流、驻点、摩擦方向与局部切向坐标 | 方向、相邻部件受到的干扰及迎角响应；平板摩阻只是解析基线 |
| 去均值扰动势 `phi` 与几何后缘 | 表达全局势场；由上下表面面心势差近似环量，构造尾迹干扰提示 | 同一条后缘的两侧配对、连通和符号；与求解器原生环量独立对照 |
| 工况、形状变化引起的场和载荷增量 | 识别真实设计变化，核对代理是否保留方向 | 固定网格扰动与重建网格分开；白盒载荷伴随不是 RANS 梯度真值 |

v5 的五个出口通道是 1+3+1。原生环量、远场诱导阻力和三载荷梯度均非 RANS 头的直接输入。修正后的压力与切向摩擦共同积分得到总阻力；诱导阻力是白盒独立校核项，不能再加一次。黏性、分离、失速区的载荷与干扰偏差由真实监督约束；没有相应覆盖时不能承诺外推。

固定尾迹在真实锐后缘保留单排近后缘解析领口（`~0.11–0.18 c`），下游采用无网格半无限 $C^2$ 精确势/弥散涡混合闭合（`soft_core_w1`）：无遮挡条带与全长解析尾迹机器精度等价；碰撞/擦壁条带通过 Stokes 半无限弥散涡速度基 + Green 单层弱源消除未切分后体壁面上的伪势跃奇异，同时在 `Cp_panel` 与 `u_e` 中直接保留约 `85%–90%` 的上游无黏下洗耦合响应，将碰撞区的涡核平滑残差（约 `12%–15%` 下洗峰值削弱）、黏性尾迹动压亏损与涡破碎留给 $F_a$ 学习。短近场的流动松弛和远场无片表示在自由尾迹中仍是独立物理验证项，不能由固定尾迹压缩或软核闭合代替。

**后缘的两个用途与 $F_a$ 尾迹信息边界分开验证。** 白盒接线定义压力闭合和尾迹传播，会改变求解出的压力、外流速度和势。修正头的尾迹提示（`phys_features[..., 10:11]`：`w_wake_cross_n` 与 `du_wake_deflect_n`）是从同一份势跃 `trailing_edge_jump(geom, phi)` 和锐边几何做的正则化 Biot–Savart 近似；平滑机身支割线参与白盒等值环量接线，但不作为独立锐边脱落源（注意：当前提示省略机身支割线会在 $y = \pm y_{\mathrm{root}}$ 形成一对假翼根尾涡而部分削弱中线尾翼处的提示幅值，且 Biot–Savart 法向洗流不包含无旋对称的黏性尾迹总压/动压亏损阴影；中线无黏下洗主体本身已由白盒 `Cp_panel`/`u_e` 承载）。单形线性探针在 `.58` 10 例真实 RANS 上证实加入 `(phi, w_wake_cross_n, du_wake_deflect_n, div_s1)` 可稳定提升 `Cp_RANS - Cp_panel` 残差解释度（多翼 `COCOANet` $R^2$ 提升 `+1% ~ +15.9%`），但公开五库中仅 `COCOANet` 提供翼身尾跨部件尾迹监督（强鸭翼/串列直接撞翼需依赖本地多翼 RANS 或专门留出消融验证，未覆盖区不承诺外推）。先冻结壁面和白盒解，在同预算、整机留出的对照中比较现用提示、含机身环量连通/尾迹走廊邻近度的提示与不提供提示。

**开发顺序**：先在同一外形比较离散扰动与实际工况响应，定位错误连接与局部场漂移；再比较未见几何上的直接预测、白盒加修正头、快代理加同一修正头。保持训练样本、分折、监督和调参预算可比，分来源与流动区间核对场、测点、载荷和端到端耗时，另报配对失败与覆盖率。只有重训消融才能据此判别哪些通道值得保留；某个输入很敏感不等于它带来收益。

### v1 工程边界（严格锁定）

| 维度 | v1 边界 | 预留扩展 |
|---|---|---|
| **流动状态** | 亚声速无激波可压缩（$M_\infty \in [0, 0.7]$，在线监控局部 $\max M_{\text{loc}} < 0.95$）、全 $Re$ 范围黏性摩阻、失速前至失速后（$\alpha \in [-10^\circ, 20^\circ]$） | 跨声速弱激波与激波-边界层干扰不在本阶段范围 |
| **几何输入** | 统一正 y 外皮半模，切面开放，整机参考量和显式双侧换算 | 作动盘是流动条件，v5 与求解场同源；公开五库不含本机多翼 |
| **物理介入层级** | **阶段 1 优先**：DPanel 固定尾迹（内置 3D Göthert）+ 解析平板 $\mathbf{C}_f^{\text{base}}$ + 外挂 APHYNITY 残差头 | 保留洁净面板出口契约，若多翼深失速外推不足再开启阶段 2 内嵌 Kirchhoff/蒸腾耦合 |
| **速度参考指标** | 生成器高速模式批量前向 + 全几何反传吞吐参考 `GRASS-plane` `B-no-token` Transolver（仅作参考，不设硬性门禁） | 精确模式走真 DPanel + $F_a$，面向单机伴随优化、外环审计与论文验证 |
| **代码与算力** | 仓内新建独立子包 `panel/neural/` + `tools/neural/`（零改动白盒 `panel/p1_*.py` 与 Route B 契约）；主力数据与训练在 **`.58` 双 RTX PRO 6000（96 GB）**，本机 RTX 5060 做开发与单测 | 与 `GRASS-plane` 通过稳定可微 Python 接口对接 |

---

## 二、总体架构：双模可插拔物理主干 + 共享 APHYNITY 修正头

为了同时解决“**直接硬连 $O(N^3)$ 精确面元法进生成器内环过慢（慢 50–200×）**”与“**代理套代理削弱物理说服力**”的根本矛盾，本架构采用**双模共享修正头**设计：

```mermaid
flowchart LR
    X["闭合 3D 表面网格 X\n+ (α, M_∞, Re_∞)"] --> GEO["网格解析几何特征层\n(质心/法向/面积/曲率/K=3邻接/Re_x)"]

    X --> FP_EX["精确物理基线 F_p^exact\n(DPanel 固定尾迹 + 3D Göthert)"]
    X -. "生成器高频内环切换" .-> FP_FAST["轻量面板代理 F̂_p\n(纯 No-Token Transolver\n海量免费 DPanel+VJP 预训练)"]

    FP_EX --> OUT["5 通道面板出口（v5）\n(Cp_panel, u_e ∈ R^3, phi)"]
    FP_FAST -.-> OUT

    GEO --> DER["解析可微派生层 (双模共用)\n∇sCp_panel / M_loc / Cf_base"]
    OUT --> DER

    DER --> FA["共享 APHYNITY 修正头 F_a\n(精确模式训练与冻结审计)\n输出 (ΔCp, ΔCf)"]
    OUT --> SUM["物理加性合成\nCp_hat = Cp_panel + ΔCp\nCf_hat = Cf_base + ΔCf"]
    DER --> SUM
    FA --> SUM

    SUM --> VS["虚拟传感器观测层 H_k\nH_surf / H_tap / H_int"]
    DER --> GUARD["在线护栏\nmax(M_loc)<0.95 + 马氏距离置信度"]
```

### 双模式的用途与待验证假设

1. **真实面元模式**：用 L1 通过的 DPanel 出口训练修正头，作模式切换的对照。准确度和优化收益须用独立高保真数据验收。
2. **高速模式**：代理学习 DPanel 的场与冻结尾迹导数，推理时复用修正头。只有当未见几何上的最终载荷、场和设计梯度都合格时才接入生成器。
3. **跨模切换鲁棒性**：对比冻结修正、真实/代理配对训练与最终场蒸馏；分别校准两种模式的护栏，并计入回退成本。

### 速度预算对照（批量 64–256 架，RTX PRO 6000，FP32）

| 模块 | 网络规模预算 | 相对 `GRASS-plane` `B-no-token` 耗时 |
|---|---|---|
| `GRASS-plane` 基线（参考） | `B-no-token`（2 层, `W=92`, 4 head, `slices=[16,8]`, ~280k 参数） | `1.0×`（约 2–6 ms/架 批量前向+VJP） |
| **$\hat{F}_p$（面板基线代理）** | 纯 No-Token Transolver（2 层, `W=96–128`, 4 head, `slices=[16,8]`） | `~0.85–1.0×` |
| **$F_a$（APHYNITY 修正头）** | No-Token Transolver（± $K=3$ 邻边残差，2 层, `W=96`, 4 head, `slices=[16,8]`） | `~0.75–0.95×` |
| **几何/派生层共享开销** | 稀疏面梯度 + 解析 $M_{\text{loc}} / \mathbf{C}_f^{\text{base}}$ + $K=3$ 邻接预建 | `~0.05–0.10×` |
| **高速模式总计（$\hat{F}_p + F_a$）** | 双模块串联共享几何编码 | **`~1.65–2.0×`（吞吐 $\ge 50\%$，待实测）** |

---

## 三、物理基线与面板出口接口（现役 `v5`：5 通道；下文保留 4 通道原型推导）

### 3.1 面板出口契约（`PanelOutlet`）

> **现役版本提示**：代码已升级至 `FEATURE_SCHEMA_V5`（`geom=16, phys=15, cond=3`；`phys` 含 Uhlman 有旋总压跃变代理 `psi_uhlman` 与 Schlichting 黏性尾迹动压亏损走廊 `psi_wake_q`），`PanelOutlet` 新增第 5 通道去均值扰动势 $\tilde{\phi}$（`panel/neural/features.py`）；下式为初代 4 通道核心物理量定义，其余几何与派生约束沿用。

无论上游是 $F_p^{\text{exact}}$ 还是 $\hat{F}_p$，跨模块只传递每面元物理量（现役 5 通道为 $(C_p^{\text{panel}}, \mathbf{u}_e, \tilde{\phi})$，早期原型为 4 通道）：

$$
\mathbf{q}_i^{\text{panel}} = \bigl(C_{p,i}^{\text{panel}},\, u_{e,x,i},\, u_{e,y,i},\, u_{e,z,i}\bigr) \in \mathbb{R}^4
$$

其中 $C_{p,i}^{\text{panel}}$ 与无量纲表面切向速度 $\mathbf{u}_{e,i} = \mathbf{U}_{e,i}/U_\infty$ 均在**物理空间**输出（$F_p^{\text{exact}}$ 经 `solve_exact_panel_outlet(..., mach=M, wake_mode="fixed")` 内置 3D Göthert 变换求解并经 `apply_gothert_loads` 还原物理空间）。

### 3.2 网格解析派生层（Exact / Fast 模式 100% 共享、全程可微）

由网格顶点 $\mathbf{X}$、拓扑邻接 `nbr[N, 3]`、工况 $(\alpha, M_\infty, Re_\infty)$ 与 $\mathbf{q}^{\text{panel}}$ 解析计算以下无量纲物理特征（严格剔除网格离散尺寸捷径 `du/dv/dA`）：

1. **几何不变量**（规范化坐标帧：平移至前缘参考原点、按特征长度 $L_{\text{ref}}$ 缩放，保证平移与尺度不变性）：
   - 规范化面心坐标 $\tilde{\mathbf{x}}_i$、单位外法向 $\mathbf{n}_i$、相邻三面法向夹角/平均曲率 $\kappa_i$、风轴投影 $\mathbf{n}_i \cdot \hat{\mathbf{u}}_\infty$。
2. **表面切向压力梯度 $\nabla_s C_{p,i}^{\text{panel}}$**：
   - 复用 DPanel 稀疏最小二乘表面梯度算子（在 $K=3$ 共边邻面上计算切向梯度向量及其沿流向分量 $\partial_s C_p = \nabla_s C_p \cdot \hat{\mathbf{u}}_e$），直接作为逆压梯度与分离失速的物理先行指标。
3. **局部等熵马赫数 $M_{\text{loc},i}$ 与激波越界监控**：
   - 由可压缩等熵压力公式（$\gamma = 1.4$）解析反推：
     $$
     M_{\text{loc},i} = \sqrt{\frac{2}{\gamma - 1}\left[\left(1 + \frac{\gamma}{2} M_\infty^2 C_{p,i}^{\text{panel}}\right)^{-\frac{\gamma-1}{\gamma}}\left(1 + \frac{\gamma-1}{2}M_\infty^2\right) - 1\right]_+}
     $$
   - 既作为高亚声速非线性压缩强度的局部特征输入 $F_a$，也在推理端实时监测 $\max_i M_{\text{loc},i}$：一旦 $\ge 0.95$ 立即触发无激波域越界标记 `shock_onset_warning=True`。
4. **局部近似雷诺数 $Re_{x,i}$ 与零成本解析平板摩阻基线 $\mathbf{C}_{f,i}^{\text{base}}$**：
   - 沿来流方向 $\hat{\mathbf{u}}_\infty$ 计算每个面元距局部前缘驻点（或同展向区段最上游前缘）的光滑近似流向弧长 $s_i = \mathrm{softplus}((\mathbf{x}_i - \mathbf{x}_{\text{le},i})\cdot\hat{\mathbf{u}}_\infty) + s_{\min}$，得 $Re_{x,i} = Re_\infty (s_i / L_{\text{ref}})$（对数编码 $\log_{10} Re_{x,i}$ 入网）；
   - 构造物理无偏的平板湍流摩阻基线（Prandtl–Schlichting 近似，方向与无黏表面切向速度对齐）：
     $$
     \mathbf{C}_{f,i}^{\text{base}} = c_{f,\text{flat}}(Re_{x,i}) \cdot \frac{\mathbf{u}_{e,i}}{\sqrt{\|\mathbf{u}_{e,i}\|^2 + \epsilon_u^2}}, \qquad c_{f,\text{flat}}(Re_x) = \frac{0.058}{\left(\max(Re_x, Re_{\min})\right)^{0.2}}
     $$
   - **设计意图**：在附着高雷诺数流动中 $\mathbf{C}_{f,i}^{\text{base}}$ 零成本吸收 70%–85% 摩阻与 $Re$ 标度律，使 APHYNITY 最小范数约束 $\min\|\Delta \mathbf{C}_f\|$ 不会把阻力向零拉偏；分离区 $F_a$ 只需输出负向 $\Delta \mathbf{C}_f$ 将总剪应力压至零或回流负值。

### 3.3 最终物理场合成与刚体力矩积分

$$
\widehat{C}_{p,i} = C_{p,i}^{\text{panel}} + \Delta C_{p,i}^{\theta}, \qquad \widehat{\mathbf{C}}_{f,i} = \mathbf{C}_{f,i}^{\text{base}} + \Delta \mathbf{C}_{f,i}^{\theta}
$$

表面局地无量纲面力密度（风轴与体轴严格解析转换）：

$$
\mathbf{f}_i = -\widehat{C}_{p,i}\,\mathbf{n}_i + \widehat{\mathbf{C}}_{f,i}^{\parallel}, \qquad \widehat{\mathbf{C}}_{f,i}^{\parallel} = \widehat{\mathbf{C}}_{f,i} - (\widehat{\mathbf{C}}_{f,i}\cdot\mathbf{n}_i)\mathbf{n}_i
$$

整机气动力与俯仰力矩严格由三维厚表面解析积分（**网络不单独回归 $C_M$ 密度**，杜绝虚假面元内力偶）：

$$
\mathbf{C}_F = \frac{1}{S_{\text{ref}}} \sum_{i=1}^{N} A_i\,\mathbf{f}_i, \qquad \mathbf{C}_M = \frac{1}{S_{\text{ref}} c_{\text{ref}}} \sum_{i=1}^{N} A_i\,(\mathbf{x}_i - \mathbf{x}_{\text{ref}}) \times \mathbf{f}_i
$$

---

## 四、神经网络主干与结构演进规范

### 4.1 面板基线代理 $\hat{F}_p$：`PanelSurrogateNet`（No-Token Transolver + Sobolev VJP）

- **定位**：拟合精确 Track 1（DPanel 固定尾迹）物理空间出口（现役 `v5` 5 通道 $(C_p^{\text{panel}}, \mathbf{u}_e, \tilde{\phi})$），主导物理为全局椭圆型势流与尾迹耦合。
- **结构**：**No-Token Transolver + 可选 $K=3$ 局部几何边残差**（`panel/neural/backbones.py::PanelSurrogateNet`，14 维纯几何/工况输入 → 2 层 `W=92, 4 heads, slices=[16, 8]` + `use_local_k3=True, edge_width=24` → 4 通道标准反归一化出口，`~152k` 参数，仅增 `6.8%`）；面积加权 `NoTokenPhysicsSlice` 全局椭圆耦合与 1 跳局部几何边差分并行，严格保持 $C^\infty$ 顶点可微性。
- **物理硬约束**：输入严格雷诺数无关（仅 `geom[10]` + $(\sin\alpha, \cos\alpha, M_\infty, \beta)$）；输出经 $\mathbf{u}_e^{\parallel} = \mathbf{u}_e - (\mathbf{u}_e\cdot\mathbf{n})\mathbf{n}$ 硬投影强制壁面切向无穿透。
- **梯度监督路线**：除表面 `asinh(Cp)`、`u_e`、$K=3$ 表面梯度 $\nabla_s C_p$ 与无黏载荷一致性外，利用 DPanel 冻结尾迹隐式伴随（`compute_exact_panel_load_gradients`，`_FixedWakeImplicit` 已内置精确全牛顿抛光，BlendedNet 覆盖率达 `100%`）离线生成精确 $\partial(C_L, C_{D,p}, C_{M,y})/\partial\mathbf{X}$，在训练期以二阶 `autograd` Sobolev VJP 损失（`--vjp-weight`）约束几何灵敏度方向余弦与幅值（16 例过拟合 `vjp_cos = 0.925 / 0.922 / 0.931`）。

### 4.2 APHYNITY 修正头 $F_a$：`AphynityCorrectionNet`（双主干 + Kirchhoff 输出头）

在完全相同的数据划分、虚拟传感器损失、APHYNITY 增广拉格朗日调度与训练步数下，对比并维护以下架构组件：

| 消融臂 / 变体 | 核心算子与参数量（`W=64`） | 全局通信 | 局部边界层与吸力峰处理机制 |
|---|---|---|---|
| **Arm A (`backbone="no_token"`)** | 纯 No-Token Transolver（`74,308` 参数）+ PGML 15 维派生物理特征每层跳跃注入（`phys_skip`） | 每层全域 $O(N)$ | 拓扑无关；依赖输入的 $\nabla_s C_p^{\text{panel}}$ 与表面 $H^1$ 光滑正则 |
| **Arm B (`backbone="hybrid_k3"`)** | Arm A + 每层并行固定宽度 $K=3$ 共边 1 跳残差（`LocalK3EdgeResidual`，`E=24`，共 `81,236` 参数，仅增 `9.3%`） | 每层全域 $O(N)$ | 以因子化边条件 $[\Delta \tilde{\mathbf{x}}_{ik}, \operatorname{asinh}(C_{p,k}^{\text{panel}} - C_{p,i}^{\text{panel}})]$ 调制邻面特征差 $\mathbf{z}_k - \mathbf{z}_i$；2 层覆盖 2 跳边界层分离区，零 CSR 散射开销 |

- **输出头演进（`v1` 纯加性 → `v2` 零初始化 Kirchhoff 乘加头）**：
  - `v1`（已淘汰）：4 通道直接预测 $(\Delta C_p, \Delta \mathbf{C}_f)$，在 $\alpha = 16^\circ\text{–}20^\circ$ 尖前缘无黏吸力峰（$C_p^{\text{panel}} \sim -18$ 至 $-74$）处易被线性能量与特征量级锁死；
  - **`v2`（现行默认，5 通道 `out_head`）**：输出 $(\alpha_\theta, \beta_\theta, \Delta \mathbf{C}_{f,\theta})$，构造物理乘加残差：
    $$
    \Delta C_p = \tanh(\alpha_\theta)\, C_p^{\text{panel}} + \beta_\theta, \qquad \Delta \mathbf{C}_f^{\parallel} = \mathbf{P}_{\mathbf{n}^\perp}(\Delta \mathbf{C}_{f,\theta})
    $$
    其中 $\tanh(\alpha_\theta) \in (-1, 1)$ 赋予模型 $O(1)$ 的 **Kirchhoff 失速吸力衰减与压缩放大能力**，输入特征/邻边压差及 `surface_h1_norm` 同步采用 $\operatorname{asinh}$ 压缩（在附着区小残差近似二次，在失速截断区不锁死梯度）；`out_head` 仍严格零初始化，保证第 0 步精确退化为 $(\Delta C_p, \Delta \mathbf{C}_f) \equiv 0$。
- **训练协议变体**：统一通过 `train_correction.py` 控制：`--h1-weight 1.0`（正统 APHYNITY 最小 $H^1$ + 自适应增广拉格朗日）、`--h1-weight 0.0`（纯容量对照上限）、`--integral-only-frac / --taps-only-frac`（异构虚拟传感器验证）。
- **胜出判据**：Arm B 仅在**验证集失速区 $C_L/C_D$ 误差或表面 $C_p/C_f$ RMSE 显著优于 Arm A（如 $\ge 5\%$）且串联总延迟仍满足 $\le 2\times$ Transolver** 时晋级默认主干；否则默认采用更轻快的 Arm A。

---

## 五、虚拟传感器与正统 APHYNITY 最小影响优化

### 5.1 异构虚拟传感器算子库（`panel/neural/sensors.py`）

将任意高保真 RANS 或风洞数据源统一抽象为作用于表面场 $\hat{\mathbf{y}} = (\widehat{C}_p, \widehat{\mathbf{C}}_f)$ 的**可微线性观测算子** $\mathcal{H}_k(\hat{\mathbf{y}})$：

| 传感器类型 | 算子定义 $\mathcal{H}_k(\hat{\mathbf{y}})$ | 适用数据源 | 监督误差项 $\mathcal{L}_k$ |
|---|---|---|---|
| **整面分布传感器** `surface` | 离线面积守恒投影（将高密 RANS 表面网格投影到 DPanel 闭表面，保持面力积分守恒），输出逐面元 $(C_p, \mathbf{C}_f)$ | BlendedNet、SHIFT-Wing（仅 $C_p$ 通道掩码开启） | 面积加权 Huber / `asinh`-MSE（分别带 `has_cp`、`has_cf` 掩码） |
| **稀疏测压点/条带传感器** `taps` | 预计算稀疏重心插值矩阵 $\mathbf{W}_{\text{tap}} \in \mathbb{R}^{M\times N}$，输出任意 3D 测压孔 $C_p$ 或展向剖面分布 | NASA 翼面风洞测压、CRM 展向 $C_p$ 截面 | 测压点加权 MSE |
| **全局积分载荷传感器** `integral` | 精确三维厚表面压力 + 摩阻风轴积分与刚体力矩积分，输出 $(C_L, C_D, C_{M,y})$ | 全部数据集 + 仅含极曲线的风洞/文献数据（支持按字段掩码如仅 $C_L, C_D$） | 带下限 floor 的相对均方误差（阻力欠预测可配略高权重） |

> **关键设计**：单条样本可以同时挂载多个传感器（例如 BlendedNet 同时激活 `surface` + `integral`；纯极曲线风洞数据仅激活 `integral`；测压风洞数据激活 `taps` + `integral`）。面板出口与 RANS 参考出口经过**同一套传感器定义**，确保量纲、参考点与积分口径零偏差。

### 5.2 表面 $H^1$ 最小影响范数与自适应增广拉格朗日

在物理基线 $F_p$ **完全冻结（零可学偏置）**的前提下，APHYNITY 优化问题写作：

$$
\min_{\theta_a} \; \mathcal{R}_{H^1}(\Delta_\theta) \qquad \text{s.t.} \qquad \mathcal{L}_k\!\left(\mathcal{H}_k(F_p + \Delta_\theta),\, \mathbf{z}_k^{\text{RANS}}\right) \le \varepsilon_k,\quad \forall k \in \{\text{surf}, \text{tap}, \text{int}\}
$$

1. **分片光滑表面面积加权 `asinh`-$H^1$ 范数**（解决仅积分观测欠定性、高迎角尖峰锁死与跨锐边伪光滑）：
   $$
   \mathcal{R}_{H^1}(\Delta) = \frac{1}{S_{\text{wet}}} \sum_{i=1}^{N} A_i \left( \tilde{p}_i^2 + \|\tilde{\mathbf{f}}_i\|^2 + \gamma_s \frac{\sum_{j \in \mathcal{N}_3(i)} w_{ij}^{\text{crease}}\,\frac{(\tilde{p}_i - \tilde{p}_j)^2 + \|\tilde{\mathbf{f}}_i - \tilde{\mathbf{f}}_j\|^2}{\|\mathbf{x}_i - \mathbf{x}_j\|^2 / L_{\text{ref}}^2 + \epsilon_h}}{\max\!\bigl(1,\sum_{j} w_{ij}^{\text{crease}}\bigr)} \right)
   $$
   其中 $\tilde{p}_i = \operatorname{asinh}(\Delta C_{p,i}/s_p)$、$\tilde{\mathbf{f}}_i = \Delta\mathbf{C}_{f,i}/s_f$，折痕解耦权重 $w_{ij}^{\text{crease}} = \max(0, \mathbf{n}_i \cdot \mathbf{n}_j)^2$ 在光滑翼面保持完整 Dirichlet 光滑，在尖后缘（$\mathbf{n}_i\cdot\mathbf{n}_j \approx -1$）与翼尖端盖棱边（$\mathbf{n}_i\cdot\mathbf{n}_j \approx 0$）自动解耦，避免端盖无黏尖峰锁死主翼修正；
   - 在仅有全局 $(C_L, C_D)$ 的样本上，最小 $H^1$ 范数自然选出**能量最小且空间光滑的唯一表面残差投影**；
   - 在低马赫附着流样本上，将 $(\Delta C_p, \Delta \mathbf{C}_f)$ 压至接近 0；在失速区则由数据约束放行必要的分离残差。

2. **自适应增广拉格朗日（Adaptive Augmented Lagrangian）更新**：
   - 每类传感器维护非负对偶乘子 $\lambda_k \ge 0$ 与目标误差容差 $\varepsilon_k$（例如初始参考：$\varepsilon_{\text{int}}$ 对应 $\Delta C_L \approx 0.01, \Delta C_D \approx 20\text{ counts}$，$\varepsilon_{\text{surf}}$ 对应 $C_p$ RMSE $\approx 0.03$）：
     $$
     \mathcal{J}_{\text{AL}}(\theta_a; \boldsymbol{\lambda}) = \mathcal{R}_{H^1}(\Delta_\theta) + \sum_{k} \left( \lambda_k (\mathcal{L}_k - \varepsilon_k) + \frac{\rho_k}{2} \max(0,\, \mathcal{L}_k - \varepsilon_k)^2 \right)
     $$
   - 每 $T_{\text{dual}}$ 个 epoch 按验证/训练滑窗传感器残差执行一次对偶上升：
     $$
     \lambda_k \leftarrow \mathrm{clip}\!\left(\lambda_k + \rho_k (\bar{\mathcal{L}}_k - \varepsilon_k),\; \lambda_{\min},\; \lambda_{\max}\right)
     $$
   - 这样既忠实于 APHYNITY 理论（达标后自动收紧残差范数、未达标时自动抬高数据保真权重），又避免人工手调异构传感器权重失衡。

---

## 六、公开数据集组合与零自算 RANS 数据流水线

### 6.1 数据源分工

| 数据源 | 角色 | 过滤与预处理规则 | 激活传感器 | 预计规模 |
|---|---|---|---|---|
| **BlendedNet**（Harvard Dataverse `10.7910/DVN/VJT9EP`） | **主力训练集 + 验证/测试集**（BWB 亚声速 $M\in[0.05,0.5]$、含失速 $\alpha\in[-10^\circ, 20^\circ]$、宽 $Re$） | 按 **几何 ID 严格划分** train/val/test（80/10/10，同构型不同迎角绝不跨 split）；从 OpenVSP/STEP 生成 DPanel `screen`/`design` 闭表面网格，面积守恒投影 RANS $(C_p, \mathbf{C}_f)$ | `surface` ($C_p + \mathbf{C}_f$) + `integral` ($C_L, C_D, C_{M,y}$) | 999 构型 / ~8,830 例（~55 GB） |
| **SHIFT-Wing 亚声速切片**（Hugging Face `luminary-shift/WING`） | **高亚声速常规翼身补充**（补齐 $M\in[0.5, 0.65]$ 与常规机翼-机身拓扑） | 仅保留 $M_\infty \le 0.68$ 且 RANS 表面 $\max M_{\text{loc}} < 0.95$ 的**严格无激波**样本；按构型家族划分 split | `surface` ($C_p$) + `integral` ($C_L, C_D$) | 视切片筛出 ~1,000–3,000 例 |
| **经典风洞极曲线与稀疏测压点**（TU Delft PROWIM 洁净翼、NASA 3D 翼风洞） | **虚拟传感器异构融合验证 + 外部零样本基准** | 统一换算至标准风轴与无量纲系数；独立留出一部分作纯测试，另一部分用于验证混合少样本微调 | `taps` + `integral`（仅 $C_L, C_D[, C_M]$） | 数十至数百工况点 |
| **DPanel 免费合成库**（仅训练 $\hat{F}_p$，零 RANS） | **面板快代理 $\hat{F}_p$ 预训练与跨构型覆盖** | BlendedNet + SHIFT-Wing 几何 + DPanel 6 设计构型 + `GRASS-plane` 1–3 翼 CST 放样闭表面，扫 $M\in[0, 0.7], \alpha\in[-10^\circ, 20^\circ]$，并采样成对微小几何微扰用于梯度/VJP 监督 | 4 通道面板出口 $(C_p^{\text{panel}}, \mathbf{u}_e)$ + 几何方向导数 | 20,000–50,000 例（.58 双 PRO 6000 可离线批算） |

#### DPanel 代理采点：固定策略 `freeass_balanced_sobol_v1`

默认[采样器](../tools/neural/build_surrogate_library.py)只给定**累计批数**，不读模型误差或验证集。批次大小和工况数是当前采样版本的计算预算，不是验收指标。

1. 一个完整批次轮遍 freeAss 的 12 个具名布局族，每族 5 个新几何，每折各 1 个。用批号、族序和折号指定几何种子，拒绝模板替换与重复构型。完整外形、工况和分折一起冻结。按族平衡不保证翼间距、重叠或后掠连续空间已均匀覆盖；按几何而非同机工况计覆盖。网格器仍只收几何。
2. 每架在 M=0.25 取 −4°、4°、12°，固定速度看升力变化。再由各族独立的固定 Sobol 序列给出 M∈[0,0.7] 和两个迎角（分别在 −10°…4°、4°…20°），在该 M 加一个 4° 同角对照。六点只用两套马赫数装配，形状梯度每架轮取一点。无黏教师不扫 Re。每批共 360 次前向、60 次梯度计划；求解失败留在分母，不按结果换样。
3. 在有真实 freeAss 的环境先排样：`python -m tools.neural.build_surrogate_library --out models/panel_surrogate/<experiment>/precompute --batches 2 --plan-only`。计算节点使用同一相对目录的 `fold_plan.json`，选卡并限制线程后执行 `python -m tools.neural.build_surrogate_library --out models/panel_surrogate/<experiment>/precompute --workers 2`。五折各自写入，重启复核已有分片、跳过已写工况。扩量只增加累计批数并重新冻结，旧前缀不一致即拒绝；无需逐批调参。自定义采样表只用于独立诊断，不与生产计划混合。
4. 现成 RANS 配对可另作固定尾迹前向来源，需遵守原几何分折。合成计划不自动合并外部分片，不包含成对几何微扰；后续加入同机微扰时沿用父几何分折。按布局记录成功率和偏差，需要调整分布时另立版本，不据最终评估调采点。

### 6.2 离线 DPanel 固定尾迹基线预计算要点（`.58`）

- 训练基线使用 `solve_exact_panel_outlet(..., mach=M, wake_mode="fixed")`。自由尾迹独立研发，不参与制标、蒸馏和配对训练；旧自由尾迹实验只作历史参考。固定尾迹分片和配对权重需证明出处，不能通过更改标记复用旧数据；
- 对固定尾迹求解未通过或网格拓扑异常的几何记录失败原因并显式隔离，不静默混入污染解；
- 统一打包为流式二进制分片（`.pt` / `.safetensors` + `manifest.json`，含 `geometry_id`、`source`、表面顶点与 `K=3` 邻接、`panel_outlet`、虚拟传感器观测与掩码），支持按几何族隔离划分和断点续跑。

---

## 七、全几何灵敏度、信任域护栏与生成器集成

1. **双模全几何梯度一致性**：
   - **精确模式**：对标量目标 $J(\widehat{C}_p, \widehat{\mathbf{C}}_f, C_L, C_D, C_M)$，先反向穿过虚拟传感器、$F_a$ 与解析派生层得到对面板出口的伴随种子 $(\bar{C}_p^{\text{panel}}, \bar{\mathbf{u}}_e)$ 及对网格顶点的直接几何梯度，再将 $(\bar{C}_p^{\text{panel}}, \bar{\mathbf{u}}_e)$ 注入 DPanel 现成的**冻结尾迹隐式伴随**（[face_sensitivity.py](../panel/face_sensitivity.py) / [p1_cst_gradient.py](../panel/p1_cst_gradient.py)）得到完整 $\partial J / \partial \mathbf{X}$；
   - **高速模式**：$\mathbf{X} \to \hat{F}_p \to \text{派生层} \to F_a \to \text{积分}$ 全程光滑可微 PyTorch 图，单次 `autograd` 完成全部面元与 CST 参数梯度反传；
   - **$\hat{F}_p$ 梯度保真监督**：在 $\hat{F}_p$ 训练损失中加入**成对几何微扰差分损失**（类似 `GRASS-plane` 的 `L_pair`）与随机方向 VJP 匹配，直接约束 $\partial \hat{F}_p/\partial \mathbf{X} \approx \partial F_p^{\text{exact}}/\partial \mathbf{X}$。
2. **生成器防“代理投机”三道护栏**：
   - **激波越界拦截**：实时输出 `max_local_mach`，若 $\ge 0.95$ 标记不可信（生成器可将其接入软惩罚约束，阻止优化器逃逸到无激波模型失效的跨声速区）；
   - **马氏距离置信度（OOD 监控）**：在 $F_a$ 标准化无量纲物理特征空间（及潜空间）拟合训练集均值与正则化协方差逆 $\Sigma^{-1}$，推理零额外反向成本地输出逐样本马氏距离置信分数 $d_M(\mathbf{x})$；
   - **交替外环真物理审计**：借鉴 `GRASS-plane` 交替训练闭环，每轮从生成器高风险/Pareto 候选抽样，切回**精确模式（$F_p^{\text{exact}} + F_a$）**核验载荷与梯度偏差，并仅微调 $\hat{F}_p$ 消除几何分布偏移（不破坏 $F_a$ 的 APHYNITY 标定）。

---

## 八、仓内模块设计与分阶段执行计划

### 8.1 目录规划（与白盒求解器严格解耦）

```text
panel/neural/
├── __init__.py
├── features.py          # 现役 v5 特征契约（5 通道 PanelOutlet、16/13/3）、K=3 邻接、稀疏表面梯度、M_loc、Re_x、解析平板 Cf 基线
├── sensors.py           # 统一虚拟传感器 H_surf / H_tap / H_int 与面积守恒表面投影
├── backbones.py         # No-Token Transolver 与混合架构（+ 固定 K=3 表面邻边残差）
├── aphynity.py          # 表面 H¹ 范数、自适应增广拉格朗日优化器与可插拔 HybridAeroModel（精确/高速双模）
├── guards.py            # max(M_loc) 激波护栏与马氏距离 OOD 置信度
└── exact_bridge.py      # 精确 DPanel 固定尾迹前向 + 冻结尾迹隐式伴随 VJP 桥接

tools/neural/
├── fetch_blendednet.py     # BlendedNet 全量/Range 子集断点下载与校验（面向 .58）
├── precompute_blendednet.py# .58 OpenVSP 尖后缘对称封盖批导出 + 固定尾迹基线 + VJP 伴随标签打包
├── train_correction.py     # 精确模式训练 APHYNITY F_a（支持 Arm A/B、异构传感器与过拟合诊断）
├── train_surrogate.py      # 免费 DPanel + Sobolev VJP 梯度监督训练快代理 F̂_p（含双模切换验证）
├── plot_training.py        # 读取 models/ 内 metrics.json 绘制训练收敛与验证对比图（与训练解耦）
└── benchmark_p3.py         # 吞吐速度与几何 VJP 微基准

models/                     # 产物管理规范主目录（权重/图表/日志 gitignore，仅跟踪记录文档）
├── README.md
├── panel_surrogate/        # DPanel 面板代理 F̂_p 实验目录 + experiment_records.md
└── rans_head/              # Panel → RANS 修正预测头 F_a 实验目录 + experiment_records.md

test/
├── test_neural_features_sensors.py   # 派生特征、平移/尺度不变性、传感器积分守恒、6D 投影与对称封盖单测
├── test_neural_aphynity_vjp.py       # H¹ 范数、增广拉格朗日、Exact/Fast VJP 与二阶 Sobolev 梯度校验
```

> **Route B 契约保护**：`panel/neural/` 为纯 PyTorch 模块，不修改现有 `panel/p1_*.py` 任何核心求解路径与 `test/test_torch_boundary_contract.py` 边界规则。

### 8.2 分阶段任务清单与硬验收门禁

#### Phase 0：核心基础设施与合成闭环验证
- [x] 实现 `features.py`（4 通道出口契约、$K=3$ 邻接、`∇sCp`、$M_{\text{loc}}$、$Re_x$、解析平板 $\mathbf{C}_f^{\text{base}}$），单测验证平移/尺度不变性与解析梯度误差 `< 1e-5`；
- [x] 实现 `sensors.py` 的三类观测、掩码与面积加权映射，验证等面积平面上的通道积分。
- [x] 验证异网格曲面真实载荷和力矩闭合，统一摩阻切向监督；补齐 FP32 出口测试（`enforce_load_conservative_projection` + `VirtualSensorSuite` 切向投影 + `extract_panel_outlet_from_state` 全 FP64 重建再转 `dtype`）。
- [x] 实现 `backbones.py`（Arm A 纯 No-Token Transolver、Arm B 混合 $K=3$ 邻边残差，`bmm` 融合与因子化边滤波）与 `aphynity.py`（表面 $H^1$ 范数 + 自适应增广拉格朗日）；
- [x] 实现 `exact_bridge.py` 并将精确模式（$M=0 / 0.4$ 固定尾迹与 $M=0.3$ 冻结涡线自由尾迹）与高速模式（Arm A/B）全几何 VJP 梯度用中心有限差分验证通过（相对误差 `< 1e-4`）；
- [x] 合成玩具测试（用 DPanel + 人工解析可压缩/黏性/失速扰动场构造混合 `surface` + 仅 `integral` 数据），验证 APHYNITY 在附着区残差自动趋零、失速区准确拟合且欠定积分样本无棋盘格震荡。
- [x] 已完成[顶点 VJP 微基准](../verification/neural/vertex_vjp_pro6000.json)，参照为同仓 DirectAeroNet。

#### Phase 1：公开数据拉取、筛选与离线 DPanel 基线批算（`.58` 双 RTX PRO 6000）
- [x] 在 `.58` 完成仿 GRASS 建仓（裸仓 `/mnt/sda/zyx/dpanel.git`、工作树 `/mnt/sda/zyx/Dpanel`、数据目录 `/mnt/sda/zyx/Dpanel/data/{blendednet,shift_wing,wind_tunnel}`，`/mnt/sda` 余量 8.7 TB，GPU 0 空闲 95.6 GB，代理 `192.168.3.43:7890` 可达）及 **BlendedNet / SHIFT-Wing / MF-VortexNet** 摸底：
  - **BlendedNet（免登直下，9,700 例 = train 8,830 / 999 个有记录构型 + test 870 / 100 构型）**：来流亚声速，局部无激波条件待核验（$M\in[0.05, 0.50], \alpha\in[-10^\circ, 20^\circ]$），VTK 5.1 二进制全纯三角**严格封闭流形**，含完整 `cp + cf_x/cf_y/cf_z`（与 `case_data.dat` 六位小数积分对齐 `<1.3e-5`）与原始 **`model.vsp3 + geom_params.ini`**；**必避格式坑**：① `case_data.dat` 统一用 `S_ref=1.0 m², c_ref=1.0 m, origin=(0,0,0)` 无量纲化；② `model.vsp3`/`geom_params.ini` 为 `mm` 而 `.vtk` 为 `m`（差 `1000×`）；③ 剔除 `train/vtk` 2 个孤儿文件（`case_4229`/`case_4639`），以 ZIP 内 `case_data.dat` 为准。
  - **SHIFT-Wing（`luminary-shift/Wing-sample` 自动审批、`luminary-shift/WING` 人工审批，需配置 `HF_TOKEN`）**：全库 10,384 例含体网格达 **9.21 TB**（禁止整库克隆）；待配 `HF_TOKEN` 后仅拉 `.json`（41 MB）筛选 $M_\infty \le 0.68$ 无激波子集（估 4,000–5,000 例），并仅用 `allow_patterns` 拉 `merged_surfaces.vtp + merged_surfaces_onshape_200k.stl`（~0.95–1.2 TB）。
  - **备选 `yiren6/MF-VortexNet`**：GitHub LFS 公开免登直连，`dataset/portable/` 仅 2.18 GB（$M\in[0.36, 0.49], \alpha\in[1^\circ, 18^\circ]$，含 `cp/cf/cl/cd/cm`）。
- [x] BlendedNet 已下载并解压，记录 4 个损坏 VTK；载荷表与可用表面样本分别计数。
- [x] 补充高亚声速、跨拓扑及固定 Re/M 的扫角数据：已通过 DRY 适配器（`tools/neural/external_adapters.py` + `precompute_external.py`）在 `.58` 全量完成 4 组外部数据集自由尾迹 + 精确 VJP 预计算（4,659/4,717 = **98.8%** L1，已解样本 **100%** VJP），并通过 5 数据集内容哈希等价类隔离与基线审计（[external_baselines_audit.json](../verification/neural/external_baselines_audit.json)）：`OptiWing3D`（1,505/1,539，高亚声速 $M\le 0.70$ + 真实 $H_{\text{tap}}$，激波护栏真跨声速召回 82%–86% / 误报 0.88%）、`MF-VortexNet`（644/644，纯三角翼 + 内域真实 $H_{\text{tap}}$）、`Double-Delta`（2,424/2,448，双三角翼大迎角全表面 $H_{\text{surf}}$）、`TUD-PROWIM-CAMB`（86/86，风洞固定 $Re/M$ 失速极曲线纯 $H_{\text{int}}$）。
- [x] 打通 `model.vsp3 + geom_params.ini`（复用 `.58` 已有 OpenVSP `vspscript` 批导出 + 尖后缘闭合 + 移除 OpenVSP 极点 792 根针状翼尖面片改用镜像对称中弧线条带封盖 + `TECluster=1.0`，`F=1484` 闭表面）→ 6D 法向感知面积加权 FUN3D `(cp, cf)` 投影（`test/case_000` 投影 `ΔCL = -0.0013` / `-0.7%`，无修正前 DPanel 自由尾迹相对 FUN3D `Cp_rmse = 0.1029`、`CL = 0.1810 vs 0.1827` 差 `-0.9%`，3 步收敛）；
- [x] 建立配置指纹、自由尾迹分片有效性过滤和投影闭合检查；[阶段 2 小样本](../verification/neural/stage2_bwb_audit.json) 53/56 通过 L1、53/53 有 VJP。
- [x] 补齐同名改输入失效、索引/分片一致性、按字段补算 VJP、固定尾迹失败隔离、多部件入口对齐及涡线面积比门槛变更的四项工程对照（见 [audit_contracts.py](../tools/neural/audit_contracts.py)、[filament_area_ratio_audit.json](../verification/neural/filament_area_ratio_audit.json)、[bwb_area_ratio_audit.json](../verification/neural/bwb_area_ratio_audit.json)）。

#### Phase 2：APHYNITY 修正头训练、主干消融与虚拟传感器验证（`.58`）
- [x] [阶段 3](../verification/neural/stage3_bwb_audit.json)：99 个训练几何 / 30 个验证几何，比较 A/C/D1/D2、主干和修正头消融、近似梯度和改网格漂移；模拟部分构型只给两项积分或从致密场随机抽 32 个测点。
- [x] 全量 874 train / 100 val 的[条件评估](../verification/neural/full_blendednet_val_audit.json)，以及 A/D1 验证几何全部 885 行载荷的[独立复算](../verification/neural/README.md)。
- [x] 接入真实测点并验证掩码和逐指标有效数；修复空指标与约束误报、数据/模型清单和测试集隔离（`OptiWing3D` + `MF-VortexNet` 真实测点、`max_dist` 翼尖越界掩码与 `(geom_entity, mesh_sha16)` 连通等价类切分已入回归并通过 5 数据集 `joint_v1_manifest.json` 校验）。
- [x] 基于统一五折数据库 `unified_cv5_manifest.json`（`12,290` 洁净 L1 / `2,165` 几何实体，4 大 RANS 拓扑）完成正交 `features_v3`（零侧滑 24 通道，`max|r|=0.7540`, `max_VIF=6.735`）全量 5 折交叉验证并完成 **Stage C Kirchhoff 物理真空/吸力平滑饱和**（详见 [rans_head/experiment_records.md](../models/rans_head/experiment_records.md)）：`route_c_v3_sat` 5 折 OOF `CL=0.00563±0.00064 / CD=14.32±1.29 cts (P95 54.6) / CMy=0.00427 / Cp=0.0798±0.0013 (med 0.0657, P95 0.168) / taps=0.0795`，全部 5/5 折无尖峰（`fold_4: 0.1461→0.0801`，`double_delta` 最差算例 `dd_19240101XC α=19°` `RMSE 28.67→0.64`）；附着低马赫（`n=3,342`）`CL=0.0012 / CD=4.54 cts / Cp=0.0341`；零样本 `PROWIM` `CL=0.0457±0.0069`（较基线 `0.0732` 降 `37.6%`）；配对快模式 `route_c_v3_sat_fast` `CD=16.53 cts / Cp=0.0809±0.0019`（`PanelSurrogateNet v3-Sat` 冻结尾迹教师 VJP 余弦 `0.942/0.915/0.944`，非 RANS 梯度真值）。

#### 固定尾迹对照实验的四模块边界（适用于历史 v4，不定义生产教师）

为避免“面元法与神经网络职责重叠”或“跑完五折后才发现边界不清”，历史 `v4` 固定尾迹对照实验按以下严格正交分工定义（依据 2026-12-25 `fold_0` Shapley/SAGE 与马赫数对照审计；现役契约已升为 `v5`）：

| 模块 | 物理目标与求解方程 | 输入 → 输出契约 | 明确覆盖（✅） | 明确排除 / 交给下游（❌） |
|---|---|---|---|---|
| **Module 1：DPanel 固定尾迹 + 3D Göthert（$F_p^{\text{exact}}$）** | 求解未变形固定尾迹上的三维线性亚声速势流偏微分方程 $(1-M_\infty^2)\phi_{xx}+\phi_{yy}+\phi_{zz}=0$（`Re` 无关，$M_\infty\in[0,0.7]$） | 正 `y` 半模网格 $\mathbf{X}$ + $(\alpha, M_\infty)$ → 5 通道 `PanelOutlet(cp, u_e_tan, phi)` （`gamma_te` 由面心势差估计） + 3-RHS 冻结尾迹精确 VJP | 全局 3D 椭圆厚度/弯度/迎角耦合、有限展弦比 Helmbold 线性可压缩放大（`M=0.50–0.70` 上较 `M=0` 降误差 `16.7%`）、固定尾迹几何梯度 | 非线性可压缩效应（Kármán–Tsien、驻点 $C_{p,0}(M)\neq 1/\beta^2$、真空极限、激波）、自由尾迹卷起/偏折、边界层黏性/摩阻/分离失速 |
| **Module 2：`PanelSurrogateNet`（$\hat{F}_p$）** | 纯 `Re` 无关的 Module 1 高速可微替代器（`SurfaceOperatorTrunk` + `K=3`） | **方案 A（`gothert_wrapper=True`）**：`12` 几何特征 + `sin(alpha_g)`（共 13 维，无 `Mach` 主干特征）→ 纯 $M=0$ 不可压缩 Laplace 核 + 精确可微 3D Göthert 仿射拉伸 $(x, \beta y, \beta z)$ 与 $1/\beta^2$ 回拉 → 5 通道 `(cp, u_e_tan, phi)` + 派生后缘势差 + Sobolev VJP | 无黏势流场与冻结尾迹导数高速拟合（严禁读取 RANS 标签或 $Re$），零 `fold_0` 分片重算，彻底消除 `Mach` 与几何数据集的混淆 | 不替代 RANS、不接触 $Re$；不加经验正驻点钳位 `cp_stag_cap` 补丁 |
| **Module 3：解析派生与物理基线层** | 零参数 $C^\infty$ 可微物理算子（Exact/Fast 100% 共用） | `SurfaceGeometry` + `PanelOutlet` + $(\alpha, M_\infty, Re_\infty)$ → `cp_base`、`cf_base(Re_s)`、`M_loc`、`phys[0..12]` | 负压真空饱和（`M=0.20–0.35` 单靠饱和降误差 `38.0%`）、Prandtl–Schlichting 平板湍流摩阻基线、局部等熵马赫数与 `q0.995 < 0.95` 激波护栏、上游尾迹因果量（`phi`、`w_wake_cross_n`、`du_wake_deflect_n`、`div_s1`） | **已发现边界**：当前 `cp_stag_cap=2.5` 未将线性 Göthert 正驻点过冲（`1/β²=1.41`）钳回精确等熵驻点 $C_{p,0}(M_\infty)$（`1.07`），待用户拍板是否收紧为物理 $C_{p,0}(M_\infty)$ |
| **Module 4：`AphynityCorrectionNet`（$F_a$）** | 最小分片光滑 $H^1$ 范数的残差修正头 | `(12 geom, 13 phys, 3 cond)` → 仅预测 $(\Delta C_p, \Delta\mathbf{C}_f) = \text{RANS} - \text{Module 1/3 基线}$ | **局部非线性可压缩**（修正 Göthert $1/\beta^2$ 驻点过冲、超临界吸力 Kármán–Tsien 放大 `psi_sonic`、Van Driest 可压缩摩阻与 $M$ 相关分离）、黏性边界层与失速分离、固定→自由尾迹效应差 | 不重复学习 3D 势流线性主解（仅在 `M_∞` 双入口中负责非线性残差，与 Module 1/2 职责正交） |

**为什么 $M_\infty$ 同时出现在 Module 1/2 与 Module 4？**
- 在 **Module 1/2**：$M_\infty$ 仅驱动**全局线性 3D Göthert 椭圆缩放**（改变整个机翼的展向/弦向势场分布与升力斜率），无法表达驻点 $C_{p,0}(M_\infty)\neq 1/\beta^2$、局部声速前非线性压缩与激波趋近；
- 在 **Module 4**：$M_\infty$（配合超临界斜坡 `psi_sonic`）仅用于修正上述**局部非线性可压缩残差**与可压缩黏性效应。`fold_0` `compressibility_mach` 组在 `attached_low_M` 占 CD SAGE `35%`、`p_psi_sonic` 位列 `Cf` SAGE 第 1（`+0.00022`）及 `CD` `+19.52 cts`，证实两者非冗余。

**`fold_0` Shapley/SAGE 可解释性审计暴露的待决策项（`fold_1..4` 启动前确认）**：
1. 正驻点过冲：`cp_stag_cap=2.5` 下 `M=0.50–0.70` 区间 `DPanel max Cp=1.221`、`Track 1=1.299` 均高于理论等熵 $C_{p,0}=1.075$，建议评估是否改为物理 $C_{p,0}(M_\infty)$；
2. `F̂_p` 的 `Mach` 通道：输出 SHAP `r=+0.962` 但边缘 `SAGE Cp_main=-0.0012`，可考虑改为显式 Göthert 缩放；
3. 弱/零通道：`p_w_wake_cross_n` 在单翼 `fold_0` 严格为 `0`（留给 `S-A RANS/` 多翼）；`p_du_wake_deflect_n`（`-0.09 cts`）、`p_cp_rec`（`-0.14 cts`）、`p_stratford`（`-1.47 cts`）与 `p_kappa_aniso`（`-1.68 cts`）在单折样本上边缘贡献微弱；
4. `OptiWing3D`（`n=39`，占 `fold_0` `6.4%`）上 `panel_cp_crossflow (-9%)`、`v4_wake_causal (-17%)` 对 `taps_rmse` 为负，反映稀疏测压高马赫薄翼权重不足与驻点/特征对齐偏差，值得在全量前复核。

#### Phase 2.5：双轨分工、DRY `SurfaceOperatorTrunk`、`FEATURE_SCHEMA_V4` 与纯五折 `fold_0` 验证（2026-12-25）
- [x] **历史双轨对照**：固定尾迹 v4 的速度和收敛率只代表该试验；旧权重不得直接改换输入基线。
- [x] **主干 DRY 与简洁因果特征 `v4`**：`panel/neural/backbones.py` 抽离共享 `SurfaceOperatorTrunk`（`PanelSurrogateNet` / `AphynityCorrectionNet` / `DirectAeroNet` 复用）与单 GEMM `NoTokenPhysicsSlice`，移除 5 处重复 `effective_cp_base`；`PanelOutlet` 升级为 **5 通道** $(C_p^{\text{panel}}, \mathbf{u}_e, \tilde{\phi})$ + 后缘势差 `gamma_te` 近似监督；`FEATURE_SCHEMA_V4` 精简为 **`(12, 13, 3)`**（4 个上游尾迹因果通道：$\operatorname{asinh}(\tilde{\phi})$、跨尾迹法向下洗、尾迹偏折速度与流线曲率散度；移除冗余 `concave_*` / `gamma_shed` / `psi_visc_wake`）。
- [x] **纯五折 CV 纪律 + 本地 STAR-CCM+ `2602` `S-A RANS/` 补缺口管线**：所有数据直接按几何实体零泄漏划分 5 折（`--cv-mode one_fold_overfit` 单折测容量，`--cv-mode five_fold` 正式五折，不再单设 holdout `test`）。`S-A RANS/` 已采用 **Conditional MaxPro + DPanel 亚声速包络**（`25` 架无桨正 `y` 半模 × `4` 迎角 = `100` 快照，`10` 族、`AR>5` `25/25`、`M>=0.50` `48` 例、`log10Re<=6.25` `52` 例），并完成 **`A01`/`C04`/`D01` 3 构型 STAR-CCM+ `2602` 纯网格开算前审计**（`622k`/`1.00M`/`867k` `<3M`、99.93–99.96% 四边形、`y+≈30`、半球 `Freestream`、`y=0` `Symmetry`，零 CFD 迭代，停在用户审核门禁前）。
- [x] **固定尾迹快代理 Göthert 包装落地（历史 `v4` 阶段）**：`PanelSurrogateNet` 支持 `gothert_wrapper=True`（纯 $M=0$ 13 维 Laplace 主干 + 精确可微 3D Göthert 拉伸/回拉，不加正驻点 `cp_stag_cap` 补丁，零 `fold_0` 分片重算）；暂按用户指示不启动 `fold_1..4`。
- [x] **`fold_0` 固定尾迹对照与 1 折过拟合闭环（`tools/neural/build_track1_cv5.py`）**：严格验收 `2,609 / 2,641 (98.79%)`（`blendednet 100%`, `optiwing3d 100%`, `double_delta 96.82%`, `mf_vortexnet 85.09%`, `valid_vjp 100%`；隔离 `dd_182100-5WA` 原始 VTU 缺陷至 `mesh_failures.json`）。`20261224_track1_v4_fold0_overfit`（`is_oof=False`）：`F_a` `CL=0.00565 / CD=13.50 cts (P95 48.76) / Cp=0.0614`，`F̂_p` `cp_main=0.0823 / u_e=0.0329 / vjp_cos=0.930/0.897/0.932 / swapCD=9.32 cts`。
- [x] 自算多翼 S-A 数据接入统一建库，成对推进特征使用 v5；直接模型允许只用通过物理审计的 S-A 标签。见[复现记录](../models/rans_head/experiment_records.md)。
- [x] **Option A（`v22 + W1`）跨七库 160 例系统性偏差审计与双模型过拟合验证（`20261229_overfit_optA_v5`）**：完成白化 LM Kutta 阻尼、正支流向 Kutta 与 4000 面原生重缩放（`6fbb187`）；160 例七库样本建网 `160/160 (100%)`、L1 准入 `151/160 (94.38%)`；`F_a` 过拟合达 `CL=0.0134 / CD=14.93 cts / Cp=0.1109`（`COCOANet` 尾迹走廊 `Cp 0.2246 → 0.0976`），3 层 `F̂_p + swap` 无黏 `CDp=14.76–18.37 cts`、切换 `swapCD=23.03 cts`、端到端 Fast Mode `CD=29.96 cts`（尾迹走廊 `Cp=0.1086`）。
- [ ] 建立固定尾迹五折，按真实教师成功与梯度可用分别记账；按构型隔离评估多翼、开关桨载荷差、效率及覆盖。

#### Phase 3：免费 DPanel 大规模预训练快代理 $\hat{F}_p$ 与速度/双模切换验收（`.58`）
- [x] 固化按布局分层、整机分折、稀疏梯度、可扩展且可重放的固定尾迹采点计划。
- [ ] 用 DPanel 离线合成覆盖 BWB + 翼身 + 1–3 翼多翼构型的固定尾迹基线及成对几何微扰，按实际制标吞吐决定总量。
- [ ] 对比 No-Token 与 K=3 + VJP 代理，显式启用训练配置、核对标签覆盖率，按端到端切换误差和梯度选模。
- [ ] **速度对照与双模验收**：
  1. **速度对照**：按当前项目口径将 GRASS-plane 作为参考；相同任务测正式权重单例、批量 64/256 架前向 + 全几何 VJP 及拒算回退成本。
  2. **双模切换一致性**：将 $F_p^{\text{exact}}$ 切换为 $\hat{F}_p$ 后，端到端 $(C_L, C_D, C_M)$ 增量偏差显著小于总 RANS 误差，且表面梯度方向余弦相似度高。

#### Phase 4：信任域护栏、多翼零样本复测与生成器对接
- [ ] 已完成局部马赫面积分位（`q0.995` vs `q0.998/q0.999/max/dual_q999` 同输入审计，`q0.995` 保留 `0.00%` 附着误报与 `1.37%` 全亚声速误报、`754/755` 联合召回 `94.91%`）、零泄露组外 `MahalanobisTrustMonitor` 与 `CalibratedRiskMonitor` 的覆盖率/超差漏报率及 GPU 回退代价审计（@20% 回退 `Exact`: `CD 14.32→8.87 cts`, `rec25=64.6%/miss=35.4%`, `rec50=74.1%`, 有效延迟 `116.8 ms/例` vs 纯 Exact `581.1 ms/例`）；待补 CRM / 串列翼等跨拓扑多翼零样本趋势复测；
- [ ] 完成 1 项代表性全几何梯度优化闭环测试（如 BWB/后掠翼跨亚声速降阻优化），并按 Sperry (2026) 准则做优化后精确模式复算审计，验证无明显“代理投机”；
- [ ] 封装面向 `GRASS-plane` 生成器的标准化冻结适配器接口，并更新 [docs/INTERFACE.md](INTERFACE.md) 与 [STATUS.md](../STATUS.md)。

---

## 九、关键风险与预案

1. **BlendedNet / SHIFT-Wing 网格拓扑不规则或带细碎缝隙**：前处理阶段对开放边/非流形边执行自动 watertight 修复或按几何参数用 OpenVSP 重新放样生成干净闭表面，再通过面积守恒投影对接原 RANS 表面场。
2. **固定尾迹配对失败或升力响应异常**：分别记录建网、镜像、收敛和载荷趋势；失败保留在原分母中，不改采样点掩盖异常。
3. **仅 $C_L/C_D$ 样本与全表面样本的梯度幅值差异**：由 APHYNITY 自适应增广拉格朗日的分传感器容差 $\varepsilon_k$ 与各自归一化 floor 隔离，防止某一类传感器主导优化。
4. **多翼强干扰深失速零样本外推不足**：若 Phase 4 实测发现双翼/三翼在深失速区平尾干扰误差偏大，接口可直接承接预留的**阶段 2（DPanel 内嵌可微 Kirchhoff 分离因子 / 蒸腾速度耦合）**，无需推翻虚拟传感器与 APHYNITY 框架。
