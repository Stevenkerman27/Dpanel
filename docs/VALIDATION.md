# 验证与基准手册

本文说明 DPanel 的测试分层、标模校准、大迎角自由尾迹基准及外部求解器对照入口。**实时测试状态与通过数只记录在 [STATUS.md](../STATUS.md)**，本文不堆叠历史跑分日志。Web UI 归档基准场（`design_convergence.json`、`benchmark_fields.npz`、`round_cap_comparison.json`）支持在 **Track 1（白盒固定尾迹；无桨且有兼容权重时可选叠加独立 RANS 修正头）** 与 **Track 2（白盒自由尾迹）** 间在线切换对照。

## 1 测试分层

| 层级 | pytest 标记 | 覆盖范围 |
|---|---|---|
| 微观测试 | `-m "not macro"` | 核函数解析/数值积分、矩阵装配、约束零空间、Kutta 闭合、双层自由尾迹收敛、几何接触与回溯、伴随中心差分、自动外壁/放样、Web/CLI 契约 |
| 宏观测试 | `-m macro` | 端到端无粘气动验证：球体解析 $C_p$、薄翼升力线斜率与加密趋势、椭圆翼环量与精确 Trefftz $C_{D,i}$、概念设计多构型扫角及自由尾迹基准 |

```powershell
# 在仓库根目录使用 myml Python；证据复算建议固定单线程
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'

# 微观全量测试
python -m pytest -q -p no:cacheprovider --strict-markers -m "not macro" test

# 宏观端到端测试
python -m pytest -q -p no:cacheprovider --strict-markers -m macro test

# 概念设计宏观扫角（输出 JSON 时设置 DPANEL_CONCEPT_OUT）
$env:DPANEL_CONCEPT_OUT = 'runs/verification/concept_sweep'
python -m pytest -q -p no:cacheprovider --strict-markers -m macro test/test_concept_macro.py
```

## 2 解析标模与网格收敛

`tools.calibration` 读取 `benchmarks/calibration/reference.json`，检验球体、薄翼、椭圆翼的误差及细化趋势：

```powershell
python -m tools.calibration --out runs/verification/macro_calibration
python -m tools.calibration --case C05 --refine --out runs/verification/macro_calibration_refine
```

### 2.1 统一表面网格与 Track 1

在 `.58` 的唯一工作树内，用空闲 GPU 和每进程两条 CPU 线程运行：

```bash
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
d=runs/studies/unified_mesh
mmgs=/home/ps/miniconda3/bin/mmgs
timeout 120 python -B -m tools.verify_blendednet_meshing --workers 3 --track1-features --out "$d/baseline.json"
timeout 90 python -B -m tools.verify_blendednet_meshing --workers 3 --track1-features --mmgs "$mmgs" --face-reference "$d/baseline.json" --out "$d/mmgs.json"
timeout 90 python -B -m tools.verify_blendednet_meshing --workers 3 --track1-features --mmgs "$mmgs" --no-root-bridge --face-reference "$d/baseline.json" --out "$d/mmgs_no_bridge.json"
timeout 90 python -B -m tools.verify_blendednet_meshing --workers 3 --track1-features --mmgs "$mmgs" --directional-support-pitch .24 --face-reference "$d/baseline.json" --out "$d/mmgs_support.json"
timeout 100 python -B -m tools.verify_metric_skin_controls --workers 3 --mmgs "$mmgs" --out "$d/metric_controls.json"
timeout 90 python -B -m tools.verify_contour_skin --workers 3 --case geom_000 geom_500 geom_949 swept-thin rounded two-wings --face-reference "$d/baseline.json" --inspection-dir "$d/inspect" --out "$d/contour.json"
timeout 90 python -B -m tools.verify_contour_skin --workers 3 --target-faces 4000 --case geom_000 geom_500 geom_949 --out "$d/bwb_sagitta4000.json"
timeout 90 python -B -m tools.verify_contour_skin --workers 3 --target-faces 3500 --stage wake --diagnose-wall --source-sampling 1.4 --case canard_layout:20261223 twin_boom_bridge:20261223 t_tail_layout:20261223 --out "$d/complex_wall_diagnosis.json"
timeout 90 python -B -m tools.verify_contour_skin --workers 3 --feature-angle 60 --target-faces 3000 --diagnose-wake --case geom_000 geom_500 geom_949 --out "$d/angle60_bwb.json"
timeout 120 python -B -m tools.verify_contour_skin --workers 3 --target-faces 3500 --source-sampling 1.4 --diagnose-wake --compare-root-bridge --compare-finite-extension --alpha 6 --case t_tail_layout:20261223 canard_layout:20261223 two-wings --out "$d/bridge_comparison.json"
timeout 90 python -B -m tools.verify_contour_skin --workers 3 --stage wake --source-sampling 1.4 --case t_tail_layout:101 twin_boom_bridge:101 canard_layout:101 --out "$d/contour_dense_cad.json"
timeout 90 python -B -m tools.verify_implicit_wake --workers 3 --compact-solve --face-reference "$d/baseline.json" --out "$d/strip_wake.json"
timeout 90 python -B -m tools.verify_implicit_wake --workers 3 --inspection-dir "$d/inspect" --case geom_000 geom_500 geom_949 two-wings --out "$d/track1_compact_integrated.json"
timeout 200 python -B -m tools.verify_web_dataset_meshes --workers 4 --preview-only --out runs/web/dataset_mesh_checks/seed0.json
timeout 120 python -B -m tools.verify_web_dataset_meshes --case blendednet --seed 1 2 3 --workers 3 --out runs/web/dataset_mesh_checks/bwb_more.json
```

默认 MMGS 试验从原始壁面建立有方向的尺寸场，按物理边长约束 $|h_i-h_j|\le0.2\,\ell_{ij}$。这对应距离为一个较小目标边长时，尺寸比不超过 1.2；尺寸场体量是预测，不能代替原生输出面数。参照 Bawin 等的尺寸梯度限制、Wallwork 等的度量体量，以及 [MMG v5.8.0 的尺寸场实现](https://github.com/MmgTools/mmg/blob/v5.8.0/src/mmgs/anisosiz_s.c)。固定前缘采样点仅用于诊断；连续曲线约束和参考面投影可参考 [CGAL v6.0.1 的原生重网格接口](https://github.com/CGAL/cgal/blob/v6.0.1/Polygon_mesh_processing/include/CGAL/Polygon_mesh_processing/remesh.h)。

`--face-reference` 设置目标，必须用实测面数判断是否可比较；`--no-root-bridge` 只关根部桥接，保留碰撞门禁。`before_repair` 保存首次推移前的双侧壁面、桥接区间及碰壁位置；正半模可视化只显示 $y\ge0$，求解内部镜像产生的两侧片段仍计入求解分组。进入生产前，在相近面数下复核半模拓扑、前缘法向及轮廓光滑度，并在共同参考面上核对压力、切速、带符号后缘势跳和诱导速度；通道有限或固定解完成不单独算通过。

轮廓试验用法向的竖直分量和邻接图最小割提取共享曲线。对两侧法向都不明确的狭窄区，割代价按物理边长计，避免零散翻面变成许多曲线。标量尺寸把最大主曲率方向的弦高近似 $\kappa s^2/8$ 与对壁距离转成密度权重，按邻边距离限制斜率，在原始三角面上线性插值，再用 [Gmsh 教程 t13 的离散曲面参数化与背景场](https://gmsh.info/doc/texinfo/gmsh.html) 生成一次表面网格。分区用于数值参数化，不代表零件，也不预声明后缘。目标面数只用于拟合尺寸场：自动估计的目标至少 2,050，显式目标可以更低，接近上限时预留曲线和接缝的面数。实际 $y\ge0$ 壁面不得超过 4,000 三角形，尾迹单独计数。任何空分区、拓扑变化、自交或面数失控均拒收。加密源模型只改变 CAD 外壁采样，不会给已是三角面的 BlendedNet 数据添加虚构曲率。

原生网格若在接缝生成一对节点完全相同、朝向相反的面，按有向曲面抵消该零厚度对；其它重复交给拓扑检查。抵消后仍完整校验流形、自交、面积和体积。`--diagnose-wall` 只在壁面自交拒收后记录源与输出的交叉面，位置用各自包围盒的坐标比例表示。

`--feature-angle` 只用于对照 Gmsh 离散面的原生特征角，生产仍为 180°。`--diagnose-wake` 把首次审计的壁面碰撞对映射到流向排、展向条带和桥接区段；能求出交点时按材料路径距离排序，否则用碰撞三角面的起点距离下界。`locations_truncated` 为真时，所列首次接触只针对门禁保留的面片对。`--compare-root-bridge` 在同一已通过壁面上额外关闭根部桥接，其余准入不变；固定载荷对照使用相同迎角、参考量与壁面。零碰撞本身不能证明桥接或载荷正确。

`--compare-finite-extension` 对比已经通过固定求解的尾迹在壁面外如何延拓。仅当所有出口都超过湿壁的最下游坐标时，沿来流把带符号的出口势跳延长同样的长度；一边用显式三角面，另一边用两条半无限解析条带之差，近场都用原面片。分别报告远段和总尾迹的壁面势与诱导速度差。此核对固定了求得的势跳，不是重新求解、远场输运、涡片自交或伴随检验。

Web 数据集预览和实时固定求解以同一个轮廓半模为准。原始 CFD 壁面按正半模保载荷投影，压力测点沿原有测点坐标插值，只有整机载荷的数据集不伪造表面场。门禁分别记录网格或求解失败、以及 RANS 头权重不可用；少量抽样验证接线和逐面对齐，不能代替全库生产验收。旧分片和历史求解只能随其原网格重放。

隐式条带验证按相同后缘、带符号势跳和终点先对照势及速度，再单独报告有限截断与半无限延伸的差异。同长度对照用“从后缘起的半无限条带减去从原终点起的半无限条带”。`--compact-solve` 进一步用同一尾迹的首末两排求解，核对载荷、后缘势跳和全部 `v5` 物理通道。这只适用于已经通过接触检查、共享流向、沿流向势跳不变的直尾迹；它不代表自由尾迹已经通过验收。

`--inspection-dir` 则从已验收的半模读取实际三角面，对照 Track 1 接入的有限直尾段压缩，保留原始第一格和弯折段。形状伴随对照要单列：冻结尾迹的导数将后缘节点位移限制在原来第一格，因此不能把这格与下游合并。

现役 Track 1 默认的**单排近后缘领口 + 无网格半无限精确/弥散闭合（`soft_core_w1`）**与全长多排解析尾迹及自由尾迹的定量对照包络如下：
1. **无遮挡条带（$d_{\mathrm{ray}} \ge 0.18\,c, w_{\mathrm{hit}} = 0$）**：算子层虚拟解析远场闭合与 6 排全长解析尾迹在 $C_L, C_{D,i}, C_{M,y}$、表面 $(C_p, \mathbf{u}_e, \phi)$、13 维 `v5` 物理特征及冻结尾迹形状导数上保持机器精度一致（载荷/场差 $< 10^{-11}$，形状梯度相对差 $\sim 10^{-8}$；`BlendedNet` / `OptiWing3D` / 无擦碰 `Double-Delta` 实测 $\mathrm{RMS}(\Delta C_p) = 0.0000$）。
2. **擦碰与穿体条带（$d_{\mathrm{ray}} < 0.18\,c, w_{\mathrm{hit}} \in (0, 1]$）**：在串列翼垂向间距扫掠 $\Delta z/c \in [0, 0.35]$（$\alpha = 5^\circ$）中，6 排未正则化解析尾迹在 $\Delta z/c \le 0.03$ 穿体/擦壁时出现伪势跃爆炸（后翼 $\min C_p = -75 \sim -194$，$C_{L,\mathrm{rear}}$ 失真至 $-3.87$），复杂鸭翼/双尾撑构型峰值达 $-344 \sim -2022$；单排领口 + 半无限弥散速度-源耦合在全区间保持平滑单调（后翼 $\min C_p \in [-5.03, -2.62]$），整机 $C_L$ 与 Track 2 自由尾迹偏差 $\le 2\%\text{–}4\%$，并在面板表面场 $C_{p,\mathrm{panel}}$ 内直接保留了自由尾迹后翼下洗减升量的 **$\sim 88\%$**（孤立后翼 $C_L = 0.231 \to$ 自由尾迹 $0.078\text{–}0.086$ vs `soft_core_w1` $0.100\text{–}0.104$；涡核膨胀至 $\sigma_{\mathrm{far}} \le 0.16\,c$ 在 $\Delta z/c \in [0.06, 0.15]$ 近距擦掠区带来约 $12\%\text{–}15\%$ 的下洗峰值平滑，后翼 $\mathrm{RMS}(\Delta C_p) \approx 0.04\text{–}0.06$）。在 `.58` 真实 `COCOANet` 翼身尾整机上，未经神经修正前的原始面板场相对 CFD RANS `Cp_rans_true` 的全机与后体 40% RMSE 在 `3/4` 构型上优于 6 排直解析尾迹（`0.156–0.201` vs `0.165–0.217`）。

## 3 概念设计与自由尾迹基准（P1 验收入口）

`tools.concept_sweep` 是多构型固定尾迹与大迎角自由尾迹的统一复现入口（自动选用 CUDA 装配/探针、CPU 线代）：

```powershell
# 六构型三档（screen/design/check）固定尾迹扫角
python -m tools.concept_sweep --case designs --out runs/studies/designs.json

# 四视图可视化导出
python -m tools.design_views --case all --config design --out runs/studies/design_views

# 自由尾迹残差、载荷稳定性与翼尖对角线敏感性
python -m tools.concept_sweep --case residuals --out runs/studies/residuals.json
python -m tools.wake_residual_study --case runs/studies/residuals.json --out runs/studies/residuals.png

# 双翼 -5°~20° 大迎角自由尾迹推进方式对比
python -m tools.concept_sweep --case high_angle --out runs/studies/high_angle.json

# 翼身连续翼根与多构型干扰
python -m tools.concept_sweep --case roots --out runs/studies/roots.json
python -m tools.concept_sweep --case junctions --out runs/studies/junctions.json
python -m tools.concept_sweep --case biplanes --out runs/studies/biplanes.json
```

P1 自由尾迹改动须按 [ROADMAP_P1.md](ROADMAP_P1.md) 统一汇报四项工程验收指标：① −5°~20° 工程收敛率；② 载荷稳定性与网格/核半径稳健性；③ 端到端求解耗时；④ 多翼干扰相对固定尾迹与外部参考的趋势一致性。

## 4 外部对照（VSPAERO / Euler）

### VSPAERO 对照

`tools.vspaero_compare` 通过独立客户端 `vspapi/` 驱动外部 OpenVSP/VSPAERO（`panel` 厚面元模式），对齐几何、参考面积与力矩参考点后比较升力曲线斜率与展向环量：

```powershell
python -m tools.vspaero_compare --vsp-root D:/3D/Projects/OpenVSP-3.56.0-win64 --out runs/verification/current_vspaero
# 扩展四构型（rect / elliptic / swept30 / bwb）：
python -m tools.vspaero_compare --vsp-root D:/3D/Projects/OpenVSP-3.56.0-win64 --case rect --case elliptic --case swept30 --case bwb --out runs/verification/current_vspaero
```

对照原则：
1. 固定尾迹诱导阻力以精确 Trefftz `CDi` 为主口径；压力阻力在 `design`/`check` 档位作工程参考；
2. 跨软件比较须记录软件版本、参考面积、尾迹设置和压缩性/弯度对齐条件，不把外部工具当作绝对真值；
3. 多翼 Euler 展向效率对照参考 `test/test_euler_span_efficiency.py`（Schirra & Watmuff 椭圆/新月单双翼与 Chao & van Dam 梯形翼）。

### 固定尾迹工程精度包络（P2-1）

统一复现命令（结果写入 [fixed_wake_envelope.json](../verification/concept_sweep/fixed_wake_envelope.json)）：

```powershell
python -m tools.fixed_wake_envelope --vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64 --device cuda --out verification/concept_sweep/fixed_wake_envelope.json
```

**适用区间**：低速至亚声速无粘附着流（$M \in [0, 0.7]$，三维 Gothert / Prandtl–Glauert 压缩性变换；线性附着迎角 $|\alpha| \le 8^\circ$）；不包含跨声速激波（$M > 0.7$）、粘性型阻与失速分离。

| 基准对照 | 条件 | 定量偏差（3D Gothert 对齐后） | 关键说明 |
|---|---|---|---|
| **Euler Chao & van Dam (2006)** 梯形翼 | $M=0.25, \alpha=4^\circ$，`12×40` | $C_L$: **−1.26%**（不可压 −3.30%）；Trefftz $C_{D,i}$: **−1.71%**（不可压 −5.57%）；$C_{D,p}$: **+2.95%** | 平端盖 vs Euler 圆端盖 |
| **Euler Schirra & Watmuff (2013)** 单/双翼 | $M=0.20, \alpha=4^\circ$，`8×32` 四构型 | 展向效率 $e$: **−0.11% ~ −0.36%**；$M=0\to 0.2$ 不变性 $|\Delta e| \le 2.5\times 10^{-4}$ | 覆盖椭圆/新月单翼及交错双翼 |
| **VSPAERO 3.57.1** 厚面元亚声速扫掠 | $M \in \{0, 0.3, 0.5\}, \alpha \in [0^\circ, 6^\circ]$ | 升力斜率差：矩翼 −3.1%~−1.1%、椭圆翼 −0.04%~+1.6%、30°后掠翼 +4.8%~+5.8%；马赫增益差 $\le 2.1\%$；矩/椭圆翼 $|\Delta C_{M,y}| \le 0.0028$ | 椭圆翼 DPanel $e=0.989$（理论 1.0），VSPAERO `CDiw` 出现 $e=1.66\text{–}1.83$ 离散失真 |
| **网格档位阻力收敛**（`taper10` / `crm`） | $\alpha=4^\circ$，`screen` / `design` / `check` | `screen`：$C_{D,i}$ −5.2% / −6.8%，$C_{D,p}$ **−13.2% / −52.8%**；`design`：$C_{D,i}$ **−1.7% / −2.6%**，$C_{D,p}$ −1.3% / −12.4% | **诱导阻力看 Trefftz `CDi`；压力阻力需达 `design`/`check` 档** |

### 自由尾迹工程基准

- `python -m tools.concept_sweep --case engineering --out verification/concept_sweep/engineering.json`：六种模型各八点；水平固定尾迹逐点参照，压力积分采用同一参考面积、原点力矩。串列翼从水平初值自由推进。CRM 共壁后翼按放样尾翼面序单独积分。
- `python -m tools.vspaero_compare --engineering --vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64 --out verification/concept_sweep/free_vsp.json`：同平面形、NACA 0012、S=4、c=1、原点力矩，厚面板、对称、8 次尾迹迭代。取 CLwtot、CMiy 和 CDiw，串列后翼按第二张涡片的 Cl 减 Clo 乘条带面积后镜像。对比升力与俯仰趋势，网格与翼型尾缘离散不同。

CRM 采用约束材料线：共壁势跃连接段沿轴向延拓，按离开连接段的展向距离和越过末端的轴向距离，在 1.5c 尺度内连续释放至流速方向。L1 检验该约束映射，direction_error 保留未约束方向差；不能将其当作无约束卷起验证。

同迎角趋势对照见 [工程极曲线](../verification/concept_sweep/engineering.json) 和 [OpenVSP](../verification/concept_sweep/free_vsp.json)。接入涡线异组有限核平滑穿越与近壁切向滑移排斥后，六构型工程基准 −5°~20° 全量达成 **48/48 (100%)** L1 收敛：串列翼 12°/16°/20° DPanel/VSPAERO 的 CL 分别为 1.183/1.254（−5.7%）、1.535/1.630（−5.9%）、1.847/2.033（−9.1%），后翼 CL 分别为 .408/.427、.516/.532、.602/.651，CM_y 分别为 −.917/−1.016、−1.181/−1.304、−1.411/−1.631。后掠翼 20° CL 为 1.172/1.229（−4.67%），CM_y 为 −.858/−.869。全迎角升力上升、后翼受扰减升及俯仰力矩变化趋势与 VSPAERO 一致。

### 推进器作动盘对照与公开风洞验证（P2-Prop）

固定尾迹位置测试见[作动盘接口](INTERFACE.md)。在同几何、同来流、同网格上比较机体增量，再比较不同网格的增量；不要把推进力加进机体升力。用解析 P1 涡面两侧速度均值独立核对跨片探针。后置盘与前置盘分别检查下洗、上洗；串列逐盘对照单独运行，推力反馈须指定性能曲线或斜率。壁面以每边四等分的 16 个等面积小三角形中心平均速度与总压，再按面常值恢复压力。网格不读盘参数。

粗网格旋向测试检查两旋向增升及内外翼环量对调，不规定最低增升。原 10 格直翼外旋向上增量 0.0129，低于旧要求 0.02；20/30/40 格为 0.0220/0.0241/0.0246。以下历史参考数值来自面心取样版，不能代表面平均版已重新通过外部对照。

复现命令：

```powershell
# 1) OpenVSP / VSPAERO 3.57.1 厚面元作动盘对照（结果写入 verification/concept_sweep/prop_wing.json）
python -m tools.prop_wing_benchmark --vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64 --device cuda --out verification/concept_sweep/prop_wing.json

# 2) TU Delft TUD-PROWIM-CAMB 公开风洞实验对照（结果写入 verification/concept_sweep/prowim_validation.json）
python -m tools.prowim_validation --device cuda --out verification/concept_sweep/prowim_validation.json
```

| 基准对照 | 构型与工况 | 定量指标（DPanel vs 参考） | 关键说明 |
|---|---|---|---|
| **OpenVSP / VSPAERO 3.57.1** 厚面元作动盘（[prop_wing.json](../verification/concept_sweep/prop_wing.json)） | NACA 0012 AR=4，$\alpha=4^\circ$，干净 / 牵引桨（内/外旋向上）/ 4 桨 DEP | 干净翼固定 `0.2665 vs 0.2685`（**0.7%**）、自由 `0.2676 vs 0.2674`（**0.07%**）；内旋向上牵引桨 `0.3121 vs 0.3143`（**0.7%**）；双向耦合感知翼面阻塞与上洗使牵引桨/DEP `CL` 升至 `0.3144 / 0.3080` | 物理趋势一致；DPanel 沿桨轴施加轴向加速（贴合风洞桨轴固连物理），VSPAERO 沿来流对齐滑流筒 |
| **TU Delft `TUD-PROWIM-CAMB`** 尾流耙（[prowim_validation.json](../verification/concept_sweep/prowim_validation.json)） | Model II ($Re_D=640{,}000$), $J=0.7, C_T=0.123$（`DOI:10.4121/0b897fed-e6b2-4922-b2c1-58828be84da5`） | 峰值总压跃升 $\max \Delta C_{p,t}$：DPanel `1.037` vs 实验 `1.053`（**−1.5%**） | 严格无散 Conway (1995) 闭式解对比真实 4 桨叶尾流总压峰值 |
| **TU Delft `TUD-PROWIM-CAMB`** 常规内翼布局 | $y_p/s=0.444$，$J\in\{0.9,0.8,0.7\}$，$\alpha\in[-4^\circ,8^\circ]$ | 固定尾迹增量 MAE：$\Delta C_{L,\mathrm{sys}}$ `0.0093`（单向）/ `0.0129`（双向），$\Delta C_{D,\mathrm{sys}}$ **`0.00262`**；自由尾迹 36/36 全收敛，双向 $\Delta C_{L,\mathrm{sys}}$ MAE **`0.0058`**、$\Delta C_{D,\mathrm{sys}}$ **`0.00211`**；$J=0.7,4^\circ$ 双向 $\Delta C_{D,\mathrm{sys}}=-0.1596$ vs 实验 `-0.1596` | Conway (1995) 全域无散滑流耦合固定与自由尾迹均与风洞天平高度一致 |
| **TU Delft `TUD-PROWIM-CAMB`** 翼尖布局（内旋向上） | $y_p=0.695\text{ m}$，$J\in\{0.9,0.8,0.7\}$，$\alpha\in[-4^\circ,8^\circ]$ | 固定尾迹增量 MAE：$\Delta C_{L,\mathrm{sys}}$ `0.0101`（单向）/ `0.0106`（双向），$\Delta C_{D,\mathrm{sys}}$ **`0.00525`**；$J=0.7,8^\circ$ 相对常规布局减阻：实验 `-0.0159` vs DPanel `-0.0113`（机体 `-0.0075`） | 准确复现 Sinnige et al. (2019) 翼尖内旋向上削弱翼尖涡减阻效应；自由尾迹全扫 36/36 全部 `converged=True` |
