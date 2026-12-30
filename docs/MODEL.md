# 求解模型定义

本文给出 DPanel 低速面元主线的**控制方程、离散形式、后缘闭合、力与积分量、尾迹三轴架构和可微链定义**。数值求解细节见 [NUMERICS.md](NUMERICS.md)，接口契约见 [INTERFACE.md](INTERFACE.md)。

## 1 适用范围

| 项 | 定义 |
|---|---|
| 介质与流动 | 无粘、定常、无旋势流（$\rho = 1, |U| = 1$）；固定尾迹支持 3D Gothert / Prandtl–Glauert 亚声速压缩性（$0 \le M \le 0.7$） |
| 几何 | 三角面元闭合外壁（升力面 + 非升力机身）+ 尾迹面；P1 线性单元 |
| 白盒双轨与独立 P3 | **Track 1**（白盒固定尾迹：默认，含隐式梯度与亚声速压缩性）与 **Track 2**（白盒自由尾迹：涡线 / 材料面片，按 [ROADMAP_P1.md](ROADMAP_P1.md) 推进），两条均支持单/双向作动盘。独立的 `panel/neural/` 模块统一消费 Track 1 的 5 通道 `PanelOutlet(cp, u_e, phi)` 与 `FEATURE_SCHEMA_V5` `(16, 15, 3)`（主线总表见 [docs/README.md](README.md)） |
| 后缘 | 尖锐后缘，Kutta 条件 $\Delta p_{\mathrm{TE}} = 0$ |
| 当前不覆盖 | 跨声速/超声速激波（$M > 0.7$）、粘性、附面层/失速、非定常、地面效应 |
| 冻结范围 | 见 [AGENTS.md](../AGENTS.md) 范围冻结项（历史移除模块见 `git log`） |

## 2 符号表

| 符号 | 含义 | 维度 / 位置 |
|---|---|---|
| $\alpha$ | 迎角（度） | 输入 |
| $U$ | 归一化来流方向 $(\cos\alpha, 0, \sin\alpha)$ | `panel/p1_solve_torch.py` |
| $x, y, z$ | 流向、展向、法向 | 全局坐标 |
| $\mu$ | 壁面顶点偶极强度（= 壁面总速度势） | $n_\mu$ |
| $\Gamma$ | 尾迹展向站位环量（按 group 分块） | $n_\Gamma$ |
| $A, W$ | 壁面 / 尾迹偶极对壁面的双层位势影响矩阵 | $n_\mu \times n_\mu$, $n_\mu \times n_\Gamma$ |
| $b$ | 来流项：壁面处 $-U \cdot x$ | $n_\mu$ |
| $M$ | 壁面精确 P1 质量矩阵 | $n_\mu \times n_\mu$ |
| $J$ | 势跳变约束 $[C \mid -H]$：$\mu_{\mathrm{up}} - \mu_{\mathrm{down}} = H \Gamma$ | $n_{\mathrm{TE}} \times (n_\mu + n_\Gamma)$ |
| $K$ | 后缘线性速度差算子（初始化与 `signed_speed` 用） | $n_{\mathrm{TE}} \times (n_\mu + n_\Gamma)$ |
| $p$ | 后缘逐站压力差向量 $\Delta C_p$ | $n_{\mathrm{TE}}$ |
| $G$ | 逐面 P1 切向梯度算子：$v = G\mu$ | $n_{\mathrm{face}} \times 3 \times n_\mu$ |
| $A_{\mathrm{ref}}, c_{\mathrm{ref}}$ | 参考面积、参考弦长（半模时均按全模口径） | 标量 |

## 3 连续形式与 P1 Galerkin 离散

采用内势为零的 Dirichlet 偶极子公式：壁面总势由连续 P1 顶点偶极 $\mu$ 表示，尾迹面势跳变由展向线性（hat）基 $\Gamma$ 插值（自由翼尖处 $\Gamma = 0$，对称连续翼根可在光滑机身段保持常数势跃）。

离散方程为：

$$A \mu + W \Gamma = b, \qquad C \mu - H \Gamma = 0$$

生产求解器唯一采用 **P1 Galerkin 弱壁面方程**：在 $M^{-1}$ 质量内积下最小化 $\|A\mu + W\Gamma - b\|_{M^{-1}}^2$（由 $M$ 的 Cholesky 因子白化实现，见 `panel/p1_galerkin_wall.py`）。多升力面由 `combine_wings` 合并为多 group 系统，各 group 独立持有 $\Gamma$ 分块。

## 4 后缘闭合（Kutta 条件）

上述方程仅确定 $\Gamma$ 为尾迹势跳变；确定 $\Gamma$ 数值的附加条件为后缘闭合：

| 特性 | `pressure`（生产默认） | `potential_jump`（可选对照） |
|---|---|---|
| 数学形式 | 软罚项最小二乘：在 $L_{\mathrm{ref}} = c_{\mathrm{ref}}$ 无量纲坐标下 $\min_{J\hat{s}=0} \|\hat{B}\hat{s} - \hat{b}_w\|^2 + w^2 \|p(\hat{s})\|^2$（$w=5$，严格几何尺度/单位不变） | 硬方程方阵：精确满足 $J\hat{s}=0$，对 $\hat{\Gamma}$ 用 Newton 求 $p(\hat{\Gamma})=0$ |
| 鲁棒性 | 适用于超定/非方阵后缘及多翼接触，无纯展向近零模态 | 粗网格或复杂几何可能出现多根或维数不匹配 |
| 失败行为 | 返回结构化状态字段（`pressure_status/success`） | 抛 `potential-jump Kutta ...`；未 pinned 时自动回退至 `pressure` |

## 5 后缘速度恢复

后缘压差在同一后缘节点的上下岸分别恢复速度后再比较 $C_p = 1 - |v|^2$，按岸排除端盖：

| 方法 | 定义 | 用途 |
|---|---|---|
| `area`（默认） | 节点同岸入射一面环的面积加权 P1 梯度：$v = \sum_f (A_f / \sum A) G_f \mu$ | 唯一生产默认（`panel/p1_te_recovery.py`） |
| `quadratic` | 同岸局部二次曲面 6 项 QR 最小二乘（不足秩自动扩环至 5 环） | 研究对照 |

## 6 力与积分量

| 量 | 定义 | 说明 |
|---|---|---|
| 面力与合力 | $f_f = -C_{p,f} A_f n_f$，$F = \sum f_f$，$M = \sum (x_f - x_{\mathrm{ref}}) \times f_f$ | `panel/p1_solve_torch.py` |
| $C_L, C_{D,\mathrm{pressure}}, C_{M,y}$ | $F\cdot L / A_{\mathrm{ref}}$，$F\cdot U / A_{\mathrm{ref}}$，$M_y / (A_{\mathrm{ref}} c_{\mathrm{ref}})$ | 压力表面积分 |
| $C_{L,\gamma}$ | $2 \int \Gamma \, dy / A_{\mathrm{ref}}$（按有向水平投影分 group 累加） | Kutta–Joukowski 环量升力 |
| $C_{D,i}$（Trefftz） | 基于 2D Trefftz 截线 $(y, z)$ 的精确多片解析/高斯互能积分（统一覆盖单翼、平行双翼、共面串列翼及非平面多翼） | `panel/trefftz_energy_exact.py`；诱导阻力评估主口径 |
| 展向效率 $e$ | $C_{L,\gamma}^2 / (\pi \cdot \mathrm{AR} \cdot C_{D,i})$ | 固定尾迹气动质量评估 |

### 6.1 亚声速压缩性变换（3D Gothert / Prandtl–Glauert）

固定尾迹支持 $M \in [0, 0.7]$（$\beta = \sqrt{1 - M^2}$）的精确三维 Gothert 仿射变换（[panel/compressibility.py](../panel/compressibility.py)）：

$$(x', y', z') = (x, \beta y, \beta z), \qquad \tan\alpha' = \beta\tan\alpha, \qquad A'_{\mathrm{ref}} = \beta A_{\mathrm{ref}}$$

在变换空间求解不可压 P1 Galerkin 方程得到 $(C_p', \Gamma')$ 后，按 $C_p = C_p' / \beta^2$、$\Gamma(y) = \Gamma'(\beta y) / \beta^2$ 映射回物理网格积分。该映射在 $M=0$ 时严格退化为恒等映射，对大展弦比退化为二维 Prandtl–Glauert（$1/\beta$），对有限展弦比自然保持三维 Gothert 升力缩放、Trefftz 诱导阻力 $C_{D,i} = C_{D,i}' / \beta^3$ 与展向效率不变量 $e = e'$。

### 6.2 推进器作动盘模型（`panel/actuator_disk.py`）

总速度场分解为 $\mathbf{u} = \mathbf{U}_\infty + \mathbf{v}_{\mathrm{disk}} + \nabla\varphi$，其中 $\mathbf{v}_{\mathrm{disk}}$ 为多盘叠加的 **Conway (1995) 精确线性化闭式解析滑流解**：
- 轴向与径向诱导速度在扁椭球坐标 $(\mu, \zeta)$ 中由半整数幂精确谐势构造（无轮毂 `conway_elliptic` 采用单半径精确闭式项 $w(r) \propto (r/R)^2(1-r^2/R^2)^{3/2} = g_2 - g_3$；含轮毂 `conway_elliptic` 与 `uniform` 采用有限项 $C^1$ 精确闭式基 $g_2(r; a_j) = (1-r^2/a_j^2)_+^{3/2}$ 线性叠加），全程仅用初等函数（无椭圆积分、无盘缘或轴线奇异），满足**全域严格不可压 $\nabla\cdot\mathbf{v}_{\mathrm{disk}} \equiv 0$**（机器精度 $10^{-15}$）、**滑流外严格无旋 $\nabla\times\mathbf{v}_{\mathrm{disk}} \equiv 0$** 以及 Conway 半速定理 $v_a(r,0) = \frac{1}{2}v_a(r,+\infty)$；理论边界为线性化无涡管收缩作动盘理论（适用于常规巡航/爬升推力载荷；重载大收缩可按需扩展至 Conway 1998 非线性涡环）。
- 盘后切向旋流 $v_\theta$ 按盘面角动量守恒归一化（任意轴对称 $v_\theta(r, x_a)\mathbf{e}_\theta$ 严格保持 $\nabla\cdot\mathbf{v}_{\mathrm{disk}} \equiv 0$），Bernoulli 总压跃升 $\Delta C_{p0}(r) = 4 w_a(r)(U_a + w_a(r))$ 精确满足盘面推力积分守恒 $\frac{1}{2}\int\Delta C_{p0}\,dA = \frac{1}{2}T_c A_{\mathrm{disk}}$。

1. **精确 Green 恒等式壁面与外部耦合**：
   - 壁面不可穿透引入单层源势弱右端项：$A\mu + W\Gamma = b_\infty - S_{\mathrm{weak}}(\mathbf{v}_{\mathrm{disk}}\cdot\mathbf{n})$；
   - 壁面总切向速度叠加盘诱导切向分量：$\mathbf{v}_t = G\mu + \mathbf{v}_{\mathrm{disk},t}$；
   - 滑流内表面压力计入 Bernoulli 总压跃升：$C_p = 1 - |\mathbf{v}_t|^2 + \Delta C_{p0}(\mathbf{x})$（同源加入 `pressure` / `potential_jump` Kutta 压差模型，无尾迹闭合体可微路径同步耦合）；
   - 自由尾迹与盘面采样使用的外部扰动势为 $\varphi(\mathbf{x}) = D_S[\mu] + D_{S_w}[\Gamma] + S_S[\mathbf{v}_{\mathrm{disk}}\cdot\mathbf{n}]$。
2. **对称与载荷口径**：无论壁面网格采用半域代数对称（`symmetry=True`）还是全展对称镜像网格（如 GRASS/CAD），所有离中线 $|y| > 10^{-9} R$ 且 `mirror_spin != "none"` 的作动盘均默认做**异向对称对转镜像**（$y \mapsto -y$、旋向与轴向镜像；中线盘不镜像；需非对称单盘时设 `mirror_spin="none"`）。半域代数对称 `symmetry=True` 严格校验镜像相容性（拒绝同向双桨有旋、中线有旋、中线侧偏轴与非对称推力；默认 `symmetry=None` 时自动退回全模求解，中线无旋涵道/喷气与对转双桨正常走半域加速）。顶层 `CL`、`CD_pressure`、`CM_y` 保持**纯机体气动力**口径，推进器直接推力、法向力、扭矩、功率、效率与系统总和单独输出至 `propulsion`。
3. **无旋流涵道/喷气与单/双向耦合**：设 `swirl=False` 关闭切向旋流（$v_\theta \equiv 0$、扭矩为零，保留精确无散轴/径向诱导与总压跃升），用于模拟涵道风扇与喷气发动机。默认 `coupling="two_way"` 在盘面采样机翼、尾迹与其余作动盘的诱导来流更新有效入流、$J_{\mathrm{eff}}$ 与推力/功率系数（支持 $C_T(J)/C_P(J)$ 曲线或斜率 `dCT_dJ`/`dCP_dJ`）；设 `coupling="one_way"` 退回名义来流（类 VSPAERO）。

## 7 尾迹模型三轴架构（固定 / 自由尾迹）

为避免把**物理表示**、**求积器**和**几何更新策略**混为一谈，DPanel 将尾迹建模显式划分为三个独立维度（注册表与守卫以 `panel/wake_velocity_methods.py` 为唯一事实来源）：

| 轴 | 核心问题 | 选择项 | 不改变什么 |
|---|---|---|---|
| **表示（Model）** | 尾迹是什么物理对象？ | 1. 未正则化 P1 面片（`analytic_edges`）<br>2. Rosenhead–Moore 正则化 P1 面片（`rm_regularized_p1`）<br>3. 有限核拉格朗日涡丝/涡带（独立求解器 `p1_filament_free_wake.py`） | 壁面方程、Kutta 条件 |
| **求值器（Evaluator）** | 该对象的诱导速度如何积分？ | 仅正则化 P1 用 `area_quadrature`（`legacy_duffy` / `projection_fan` / `projection_fan_adaptive`）及阶数/条带/近远场参数 | 物理模型定义与尾迹拓扑 |
| **更新（Update）** | 自由尾迹节点在迭代间如何推进？ | `solve_steady_free_wake`（面片材料线/流向边推进）或 `solve_filament_free_wake`（涡带推进）、松弛因子、局部步长与几何检查 | 固定几何下的速度场定义 |

### 两种现役自由尾迹路线

1. **连续 P1 偶极子材料面片（`solve_steady_free_wake`）**：
   - 每个尾迹三角形携带线性 $\mu$，诱导速度由边界线涡与面内分布涡 $\nabla_s \mu \times n$ 组成；
   - 支持双侧势差分探针、解析核（`analytic_edges`）及显式核正则化（`rm_regularized_p1`，以显式 `core_radius` 替代随网格缩小的探针距离，见 [ROADMAP_P1.md](ROADMAP_P1.md) P1-3）；
   - 天然支持下游实体裁切分段（多流体区间独立积分）。
2. **有限核涡线/涡带（`solve_filament_free_wake`）**：
   - 携带显式 Rosenhead–Moore 涡核 $a$ 的有向涡线段求和（Biot–Savart 正则化核），无需面片双侧势探针；
   - 适合强翼尖卷起与大迎角快速推进，当前要求每条材料线为单一流体区间。

> `legacy_gauss` 仅为兼容旧快照重放保留，非公开模型；`lagrangian_filaments` 在 `p1_coupled_material_wake` 中显式拒绝（涡线自由尾迹走独立入口 `solve_filament_free_wake`）。

### Track 1 固定尾迹单排近后缘领口与半无限精确/弥散闭合（Option W1, `soft_core_w1`）

复杂多翼/多机身构型（鸭翼、串列翼、双尾撑、翼吊短舱）在多排直挤出固定尾迹下不可避免地发生下游尾迹面片切穿后体。为从几何上根除跨部件穿插尾迹网格、消除启发式推移折叠与翼身交界尖峰，同时保持单次矩阵分解跨迎角极曲线复用与隐式伴随可微性，Track 1 默认采用**单排近后缘解析领口 + 无网格半无限精确/弥散混合闭合**（[panel/p1_wake_collision_w1.py](../panel/p1_wake_collision_w1.py)）：

1. **单排近后缘解析领口（`W_near`）**：每个结构化升力组的物理尾迹网格收缩为紧贴真实锐后缘（`sharp_te`）的**单排短解析 P1 偶极领口**（`row == 0`，步长 $\min(s_1, 0.18\,c_{\mathrm{ref}})$；光滑机身等值环量贯通支割线收紧为沿局部外法向微抬的 $0.04\,c_{\mathrm{ref}}$ 外侧微缝，Web 显示层仅渲染 `sharp_te` 真实脱落领口而隐藏零涡量机身支割线）。三维非结构翼身/挂架 T 型交界角点在所属连通 `sharp_te` 段自身保留 $\ge 2$ 个干净站位时豁免非线性压力 Kutta 配点，直接沿同段相邻干净后缘站保持常值环量贯通。
2. **无网格半无限 $C^2$ 精确势/弥散涡混合闭合（`W_far`）**：在领口下缘 $\mathbf{p}_1$ 下游（$s \in [0, \infty)$ 沿 $+\hat{\mathbf{e}}_x$），按射线距下游实体的最小间隙 $d_{\mathrm{ray}}$ 与内点立体角绕数构造逐条带 $C^2$ 五次障碍权重 $w_{\mathrm{hit}, j} \in [0, 1]$（$d_{\mathrm{ray}} \ge 0.18\,c_{\mathrm{ref}}$ 时 $w_{\mathrm{hit}, j}=0$；$d_{\mathrm{ray}} \le 0.08\,c_{\mathrm{ref}}$ 或穿体时 $w_{\mathrm{hit}, j}=1$），满足逐条带 Helmholtz 涡量守恒（$\nabla\cdot\boldsymbol{\omega}=0$）：
   - **无遮挡分量 $(1 - w_{\mathrm{hit}, j})$**：直接在算子层装配虚拟解析 P1 远场闭合四边形 $[\mathbf{p}_1, \mathbf{p}_1 + \Delta x_{\mathrm{far}}\hat{\mathbf{e}}_x]$（不存入 `wake_faces`），使无碰壁升力面与原全长解析尾迹在载荷、$C_p$、`v5` 特征与冻结尾迹隐式伴随上保持机器精度（$< 10^{-12}$）等价；
   - **擦碰/穿体分量 $w_{\mathrm{hit}, j}$**：由自封闭 Stokes 半无限弥散涡片（领口交接边采用紧核 $\sigma_{\mathrm{junc}} = 2\times 10^{-4}c_{\mathrm{ref}}$ 精确抵消 $\mathbf{p}_1$ 人工截断线涡，下游侧边射线与 4 点 Gauss 面内展向斜率涡射线的核半径随障碍平滑膨胀至 $\sigma_{\mathrm{far}} \le 0.16\,c_{\mathrm{ref}}$ 并满足条带宽度重叠下界）预装配单位环量速度基 $\mathbf{V}_{\mathrm{wall}}^{(w)}$，按与作动盘同源的 Green 内势为零恒等式线性耦合入壁面方程与表面切速：
   $$A\boldsymbol{\mu} + \bigl(W_{\mathrm{near}} + W_{\mathrm{pot,far}}^{(1-w)} + S_{\mathrm{weak}}(\mathbf{V}_{\mathrm{wall}}^{(w)}\cdot\mathbf{n})\bigr)\boldsymbol{\Gamma} = \mathbf{b}_{xyz}\mathbf{U}, \qquad \mathbf{u}_{\mathrm{tan}} = G\boldsymbol{\mu} + \mathbf{V}_{\mathrm{tan}}^{(w)}\boldsymbol{\Gamma}$$
   碰撞尾迹的黏性耗散、涡破碎与分离交由下游 `panel/neural/` 修正头 $F_a$（结合因果跨部件尾迹冲刷特征 `phys_features[..., 10:12]` 与 Uhlman/动压走廊特征 `phys_features[..., 13:15]`）修正。
3. **Track 2 单排领口 + 无横向连边独立涡丝与 Uhlman 泊松压力恢复（`near_wake_mode="w1_strands"`，与 Track 1 同源 DRY）**：
   - `solve_filament_free_wake(..., near_wake_mode="w1_strands")` 直接冻结并复用上述单排 `W1` 解析偶极领口（`row 0 -> row 1`），在 `row 1` 下游解除全部横向网格连边与三角剖分，仅推进一维独立节点流线涡丝 $G_j = \bar{H}_{j-1} - \bar{H}_j$（相邻涡丝可分别从下游机翼/V 尾上、下表面独立分叉滑移而无拓扑撕裂）；
   - 远端有旋涡丝与 Track 1 `W1` 共用同一算子 `couple_rotational_wake_basis_to_ops`（隐式单步耦合入 $W_{\mathrm{total}} = W_{\mathrm{collar}} + S_{\mathrm{weak}}(\mathbf{V}_{\mathrm{wall}}\cdot\mathbf{n})$ 与 $\mathbf{u}_{\mathrm{tan}} = G\boldsymbol{\mu} + \mathbf{V}_{\mathrm{tan}}\boldsymbol{\Gamma}$，无需滞后 Picard 外迭代），并在每步通过折叠连续几何顶点投影算子 $P^T A P \mathbf{h}_v = P^T \mathbf{r}_{\mathrm{Uhlman}}$ 求解 Uhlman (1992) / DUST 有旋总压跃升边界积分方程 $D^-[H](\mathbf{x}) = \int (\boldsymbol{\omega}\times\mathbf{U})\cdot\nabla_y G\,dV$，将有旋 Bernoulli 压力修正 $\Delta C_{p,\mathrm{Uhlman}} = 2H/U_\infty^2$ 恢复至壁面 $C_p$ 与气动载荷。未指定 `w1_strands` 时，自由尾迹入口按原契约恢复多排结构化尾迹网格。

### 固定尾迹的隐式直条带与自由尾迹交接

在已通过接触检查的直尾迹上，可以只保存有向后缘段 $[a,b]$、公共释放方向 $d$ 和端点势跳。令 $X=a+t(b-a)+s d$，$t\in[0,1]$、$s\ge0$，势跳沿 $t$ 线性、沿 $s$ 不变。常数势跳的影响是条带的有向立体角；线性项的第一矩可用平面内分部积分化为释放边和两条射线上的边界积分，两条射线的对数远端项相消。对同一势求梯度得到速度。等长有限条带由两条错位的半无限条带相减得到。这个构造既保留势跳所需的幅值和符号，也避免用流向节点数表达完全相同的势和速度。见 [实现](../panel/p1_implicit_wake.py)、[验证](VALIDATION.md#21-统一表面网格与-track-1) 及 [FLOWPanel 刚性尾迹实现](https://github.com/byuflowlab/FLOWPanel.jl)。

独立 `panel/neural/`（`v5` 契约）读取的 Track 1 出口仍是壁面压力、切速、扰动势及带方向的后缘势跳和诱导派生量。无需把下游三角形交给修正头；压成一个总环量会丢掉展向分布和多翼干扰。无核条带在其表面没有唯一的双侧值，软核的势和梯度可以叠加，却不等同于允许尾迹进入实体。下游有实体或近场明显弯曲时，需要保留与真实壁面一致的局部释放、散射和流体区间。

自由尾迹优先验证短近场 P1 片与远场无面片表示的交接。交接面必须传递有向环量、平衡尾片和涡量通量，壁面不穿透仍由面元散射处理，不能把两侧诱导简单相加后省略壁面反馈。已有远场涡丝对照不能直接转正。可对比 [Willis 的高阶面元法与复杂几何尾迹](https://www.rle.mit.edu/cpg/documents/willis.pdf) 的近壁处理、[FLOWUnsteady](https://flow.byu.edu/FLOWUnsteady/theory/rvpm/) 的涡粒子输运，以及 [Marichal 等的二维粒子网格与浸入界面方法](https://doi.org/10.1016/j.jcp.2019.05.033)。后两者提供避免远场面片开裂的表示和固壁耦合思路，不直接提供厚体 Dirichlet 双极势跳的替代。

## 8 可微链定义

| 项 | 定义 |
|---|---|
| 设计变量 | 固定拓扑下的外壁顶点坐标 $X$、参考面积、作动盘几何/载荷参数（中心、直径、$C_T$、$C_P$），以及到外壁的可微映射（CST、GRASS 连续参数、隐式曲面 `panel/implicit_wall.py`） |
| 固定尾迹隐式伴随 | 设平稳性条件 $F(s, \theta) = 0$，由隐式函数定理得 $ds/d\theta = -(\partial F/\partial s)^{-1}\partial F/\partial \theta$。`pressure` 复用精确 Hessian 的 Cholesky，`potential_jump` 复用闭合 Jacobian 转置 LU；多载荷批量 VJP 共享装配与因子（`panel/p1_cst_gradient.py`、`panel/automatic_wake.py`） |
| 外壁定义域原则 | 形状导数只取决于流体可见外壁；内埋截面若通过样条影响外露外壁，则经样条传递，不按截面中心位置屏蔽变量。多活动隐式曲面 $\phi_i(X,q)=0$ 解法向/交线一阶运动 $\nabla\phi_i \cdot \delta X = -\partial_q \phi_i \delta q$ |
| 自由尾迹优化口径 | 工程优化阶段默认**冻结末次收敛尾迹**复用固定尾迹伴随（快且稳）；精确平衡隐式伴随（`panel/material_adjoint.py`，解 $(I - T_y)^T \lambda = J_y$）仅限未裁切强平衡研究算例，P1 阶段不投入扩展 |

## 9 约定与不变量

1. 无量纲化：$|U| = 1, \rho = 1$；所有力系数按 $\frac{1}{2}\rho U^2 A_{\mathrm{ref}}$ 归一化。
2. 对称半模：$A_{\mathrm{ref}}$、$c_{\mathrm{ref}}$ 按全模给出；$C_{L,\gamma}$ 含镜像系数 2。
3. 自由翼尖 $\Gamma = 0$；多升力面 $\Gamma$ 按 group 独立，不跨组混用。
4. 自由尾迹区分**L1 工程收敛**与**L2 物理平衡诊断**（[NUMERICS.md](NUMERICS.md) §8）。
5. `solution_status` 是数值灾变门，不是气动精度门（[NUMERICS.md](NUMERICS.md) §6）。
