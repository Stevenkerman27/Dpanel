# 智能气动半模复审：Gmsh → DPanel → RANS 壁面场与载荷

**结论：架构方向值得保留，当前 v8 半模不宜启动正式批量制标、选模或设计优化。** 最大风险是训练和验证把同一个半模解释成不同的气动力，且统一建库可能改写场标签。先解决这些问题，比增加网络容量更有价值。完成后优先验收低马赫、小迎角、同类单翼的快速筛选；大迎角、异构多翼和设计梯度另行验收。

审阅对象为 2026-12-22 本地 `c789b5b` **加开发中的工作区**，含尚未入库的 Gmsh 5.0.0、`gmsh5_half_curv_v8`、`dual_p1_conservative_v8` 与求解器修改。仅考察对称几何、对称边界条件、零侧滑、正 y 半域。几何在 y=0 切开，切面不算湿壁。只讨论对称解支；不对非对称失速作保证。

目标按 [P3 路线图](../../docs/ROADMAP_P3_NEURAL.md) 定义：逼近指定 RANS 数据的壁面 Cp、切向 Cf、CL、总 CD、CMy 和可用于设计的敏感性。Gmsh 此处生成表面三角形，不产生边界层体网格；网络不输出体流场，不能从载荷精度推出体场精度。下文 1 count = 10⁻⁴ CD；CDp 为压力项，不能当作总 CD 或 Trefftz CDi。

## 1. 批量训练前必须解决的问题

### P0：半模系数跨设备丢失，连无误差的预测也会被罚

按整机参考面积和弦长归一，半侧面力为 `dF = (−Cp n + Cf_tan) dS`，对称配对贡献为 `(2dFx, 0, 2dFz)`，俯仰力矩为 `2dMy`。系数只能乘一次。当前 [training_common.py](../../tools/neural/training_common.py) 的拼批保留系数（1081），`_to_device` 重建几何却漏字段（1114–1128），[积分器](../../panel/neural/sensors.py) 回退到 1（44–54）。而 `_build_diff_geom` 又按坐标推回 2。CPU → CPU 已足以触发。

- 用 3 个 BWB、2 个双三角翼的 v8 缓存 Cp 重放，5/5 个样本的 CL、CDp、CMy 均减半。例如 geom_033 的 CL 为 0.049689 → 0.024844 → 0.049689（拼批 → 设备 → 可微）。只重放压力积分，未把缺失 Cf 当成 RANS 零摩阻。
- 用矩形翼、人工 Cp=−6z，让代理**逐点复制**目标 Cp 与速度。[evaluate_surrogate](../../tools/neural/train_surrogate.py) 仅切换 VJP 可用标志，场误差始终为零，载荷 MAE 却从全零变为 **CL 0.20543、CDp 179.73 counts、CMy 0.03484**。原因是 205–246 行用不同几何积分预测与目标，批内任一有效 VJP 就会触发；这些指标直接进入 282–289 行的选模分数。此处 VJP 是分支开关，未测试其物理精度。
- 普通路径还会改变 v3 展向原点和镜像分箱（[features.py](../../panel/neural/features.py) 615–634、990–994）。补乘最终载荷不能修复输入特征、训练损失和风险拟合。另有独立问题：[sensors.py](../../panel/neural/sensors.py) 54–85 对返回的三维 `force` 连 y 分量也翻倍，不能作为对称整机侧力。此项不直接污染零侧滑三系数。

**验收**：从记录到几何、设备、可微重建和护栏传同一显式半模元数据；校验与边界拓扑相符。对照单例、异长混批、VJP 有无和混合、CPU/GPU、写盘恢复；复制目标必须得到零误差，真实标签扰动应改变损失，镜像后整机侧力为零。排查受影响的半模权重和校准结果；不据此否定旧版训练。

### P0：同名投影走了两种算法，建库还把源载荷复制成投影载荷

[预计算](../../tools/neural/precompute_engine.py) 621–636 传源顶点、面和顶点 Cp/Cf；[统一库](../../tools/neural/unified_db.py) 260–270 重新投影时只传面值。[投影函数](../../panel/neural/sensors.py) 965–1013 因而退回普通求积，仍标为 Dual-P1。建库 850–854 用新场覆盖原标签，并将 `loads_vtk` 同时填入 `loads_proj`。这样保存的二者相等没有独立验证价值。

同一矩形半翼人工光滑顶点场，从 2,122 面投到 656 面：两条入口均报守恒，约束残差均 <2×10⁻¹⁴，却有 **Cp 面积加权 RMS 差 0.02949，最大差 0.22386**。这是投影分歧，不是网络对 RANS 的误差。有限个力和力矩约束无法保证局部峰值、梯度和摩阻分布正确。

另须区分源域与目标域。目标半模接收双侧源时，先按对称性取半侧目标力，再按整机口径积分是合理的。若原始 CFD 已是半域且参考量为整机，[源积分](../../tools/neural/unified_db.py) 230–240 未乘 2，还按整机检查半侧滚转/侧力；[预计算](../../tools/neural/precompute_engine.py) 610–620 也未指定源对称系数。此为条件风险，未判定现存各源文件均受影响。

**验收**：源和目标分别记录域、参考量、切面及实际使用的投影方法；顶点数据可用时共用同一入口，回退必须显式记录。用落盘后场独立复积压力与摩擦分项，核对源、投影、原始力表，报告修正前后场差、未覆盖面积、切向误差和前缘峰值。用同一半模重建前后场与载荷对照，不依赖版本名判断。

### P1：不同机翼的驻点和吸力峰混入彼此的边界层特征

[features.py](../../panel/neural/features.py) 707–722 已按连通部件算局部弦长等；986–1021 对驻点、峰值重新按整架机的展向分箱聚合，再由 1002–1003、1033 算 Re_s 和平板摩阻。相同归一化展向位置可能属于两条不同的流线。

反例：两片相同的半翼，确认 2 个部件，固定两翼的局部 Cp 和外缘速度，只将后翼间距从 1.5c 改成 3c，前翼 Re_s 中位数从 **1.344×10⁶ 变成 2.838×10⁶**。这不是重新求解后的物理干扰。应让驻点与峰值在同一翼面分区内计算，跨翼干扰由面元出口和全局网络传递。机翼与机身做布尔并集后仅靠连通分量还不够，需要携带升力面、蒙皮和融合区标识；垂尾不能照搬以 y 为展向、n_z 区分上下表面的假设。

## 2. Gmsh 半模：剖分质量、几何保真与气动收敛分开验收

[单翼实现](../../panel/universal_mesher.py) 1970–2687 将翼面表示为 z 上下两张图，前后缘独立按弧长布点，保留结构化领口，内区用 Gmsh 算法 6 在平面剖分再抬升、平滑并封尖。适合单值翼面，不能概括所有飞机。多部件 4366–5059 走 OCC 几何、半域边界提取、尺寸回调与瘦片处理。两者都只调用 `generate(2)`。v8 的 5 个缓存样本均在正半域，P95 长宽比 2.85–3.56，曲率版比缓存均匀版少 12.6%–18.4% 的面；两组目标面数和几何提取方式并未锁定，不能归因于曲率单项。

### 几何误差不会随加密消失

独立生成 NACA 0010 半模；矩形翼根弦和指定半展均为 1，65° 三角翼根弦为 1。面积按正向 z 投影积分，均相对输入设计值。六张网格均通过半域边界、非流形边、绕序和退化面检查。

| 形状 | 目标面数 | 实际面数 | 实际半展/指定半展 | 投影面积/指定面积 | P95 长宽比 |
|---|---:|---:|---:|---:|---:|
| 矩形 | 400 / 1050 / 1800 | 656 / 1328 / 2122 | 1.0447 / 1.0450 / 1.0449 | 1.0303 / 1.0305 / 1.0305 | 2.99 / 2.89 / 2.82 |
| 三角 | 400 / 1050 / 1800 | 868 / 1692 / 2540 | 0.9746 / 0.9746 / 0.9746 | 0.9993 / 0.9993 / 0.9993 | 4.47 / 3.02 / 2.89 |

[翼尖裁剪](../../panel/universal_mesher.py) 1920–1967 以根弦比例截短尖端，2616–2647 再按半厚度向外鼓出端盖。若用户指定的是最后一个未封口截面，外鼓可以是设计选择；若给的是实际半展或原始 CFD 外形，网格代表的机翼就变了。三角翼面积接近不代表展长正确。应明确端盖契约：以设计外包络为准，在内部过渡；显式记录钝缘转尖、最小厚度、剪尖和外鼓误差。分别验证原面双向距离、投影面积、半展、扭转、局部弦厚、后缘链及翼身交线；加密时锁定原始参考量。实际面数偏离目标明显，计算预算应按实测面数和显存制定。

### 正常求解对照

矩形翼，α=5°、M=0.25，整机 S=2、c=1、参考点 (0.25,0,0)。本机 CPU 4 线程，每次包含建面元模型与出口求解，未含剖分、网络及 VJP，单次计时含冷启动。

| 输入半面数 | 内部壁面数 | 固定 CL / CDp counts | 自由 CL / CDp counts / CMy | 固定 / 自由秒 |
|---:|---:|---:|---:|---:|
| 656 | 1312 | 0.22755 / 88.48 | 0.22889 / 90.68 / 0.01311 | 4.72 / 11.79 |
| 986 | 1972 | 0.22836 / 87.55 | 0.22971 / 89.73 / 0.01228 | 10.34 / 25.10 |
| 1328 | 2656 | 0.22865 / 86.78 | 0.23001 / 88.96 / 0.01194 | 18.25 / 41.46 |

固定 3/3 接受、涡线自由 3/3 L1 通过，出口半侧积分与状态三系数最大差 3.34×10⁻¹⁶ 以内。最细两档自由 ΔCL≈0.00030、ΔCDp≈−0.78 count、ΔCMy≈−0.00034。只说明此处数值趋稳；L1 不是网格误差界，L2 仍只作诊断。内部 [automatic_wake.py](../../panel/automatic_wake.py) 617–641 补镜像，虽可利用对称性降阶，却不能把输入面数减半直接当成求解加速倍数。

### 网格器的工程风险

- **全局状态**：已复现调用者事先建立的 Gmsh 模型在一次剖分后消失。两个入口在借用会话时仍执行 `gmsh.clear()`（2415–2499、4536–4983）。[预计算](../../tools/neural/precompute_engine.py) 415–442、833–853 默认线程预取，缓存锁未覆盖 mesh_loader；[双三角翼缓存](../../tools/neural/external_adapters.py) 875–893 同名临时文件也可竞争。会话被清除已证实，并发错网格或丢样是风险，未做破坏性并发复现。建议每进程独占 Gmsh、按几何去重构建后只读预取；对照冷缓存串行/并发的几何哈希、失败数和完整分母。
- **证据范围**：[旧网格门禁](../../tools/neural/audit_mesh_quality_upgrade.py) 497–530 只查能否建模及长宽比。v7 的 1437/1437 不能代表 v8 的几何、L1 或 RANS 精度。[v8 验证脚本](../../tools/neural/verify_half_curv_v8_freewake.py) 70–85、814–827 对每档 BWB 重估 S、弦和取矩点，S/b 为平均几何弦，通常不是 MAC；网格表未保留 L1。878–905 将未过滤的固定/自由 CL 相关性作为趋势之一，没有独立多翼参考。审阅时本地 v8 目录只有样本和三幅图，未见完整四项结果。
- **放行条件**：同一物理参考量，沿 −5° 至 20° 逐点报告 L1 与失败原因、载荷加密和核半径稳健性、含剖分的端到端耗时，以及多翼分翼和整机对固定尾迹、VSPAERO/Euler 的趋势。保留失败点，相关性不能代替偏差或外部真值。这里没有改算法，也没有把单角对照算作四项全部通过。

## 3. 网络是否值得继续

保留 A（直接场预测）作为同预算对照；C（真实面元出口 + 残差头）作物理参照；D1（代理出口 + 共享残差头）用于批量筛选。面积加权全局聚合适合不均匀网格，K=3 邻接能提取局部变化，切向摩擦和从场积分载荷可以直接检查。C 的“Exact”只指面元出口。吸力饱和对面元极值有用，但 [修正头](../../panel/neural/backbones.py) 644–653 仍有无界加性项，[最终场](../../panel/neural/aphynity.py) 296–309 无硬压力界；不能把它解释成求出了边界层、分离点或失速机理。

### 历史证据，不能当成 v8 半模成绩

读取 Stage B/C 两份本地 `cv5_oof_summary.json` 的 **pooled_oof**，不是各折 P95 的平均。12,290 条为通过面元 L1 的清洁样本，其中 CMy 11,486、稠密 Cp/Cf 10,878。652 条清洁但面元失败记录单列；[建库](../../tools/neural/unified_db.py) 944–963 只将成功样本送入共同池。A 和 D1 在可独立运行的更大集合上仍需验证。

| 路线 | CL MAE | CD MAE / P95 (counts) | CMy MAE | Cp 每例 RMSE 均值 / P95 | Cf RMSE 均值 |
|---|---:|---:|---:|---:|---:|
| A v3 | .00762 | 19.05 / 72.80 | .00565 | .0725 / .1392 | .000380 |
| C v3 | .00524 | 14.06 / 53.06 | .00382 | .0905 / .1814 | .000374 |
| C v3-Sat | .00563 | 14.32 / 54.27 | .00427 | .0798 / .1676 | .000377 |
| D1 v3 | .00643 | 15.56 / 58.44 | .00469 | .0803 / .1695 | .000383 |
| D1 v3-Sat | .00668 | 16.53 / 61.77 | .00510 | .0809 / .1697 | .000386 |

- C-Sat 改善 C 的 Cp，但三项载荷均值略退；D1-Sat 在表中各列均未优于 D1。A 的 Cp 最好。不能仅因某组尖峰改善而锁定所有路线共用的最优配置。建议在同一半模划分上做有/无饱和、直接 A、固定尾迹低成本教师对照，报告配对几何置信区间和局部峰值。
- [分组](../../tools/neural/eval_cv5_oof.py) 按角度和马赫数，不等于流态标注。|α|<8° 且 M<0.35 的 3,342 例，C-Sat / D1-Sat 的 CD MAE 为 4.54 / 4.90；|α|≥12° 的 4,308 例为 **29.17 / 33.33**，P95 **86.18 / 96.49**，Cp RMSE 均值约 0.132 / 0.131。D1-Sat 在 MF-VortexNet 的 CD P95 为 108.64。应另测固定几何、Re、M 极曲线的 CLmax、失速角、力矩拐点与阻力增长；不凭角度阈值宣布失速已学会。
- [训练](../../tools/neural/train_correction.py) 330–387 用验证折选权重，再用训练记录拟合风险；风险回归分组留出不等于基网络从未见过这些记录。该五折可支持开发比较，不能称独立盲测。冻结结构和阈值后另留几何族；校准采用内层留出或交叉拟合，外层只评分一次。

### 回退成本与精度不能拼接

[护栏审计](../../tools/neural/audit_stage_c_guards.py) 119–151、182–199、273–343。历史 20% 目标拒绝率下：

| 评分依据 | 放行组 CD MAE / P95 (counts) | >25 counts 召回 | 代价 |
|---|---:|---:|---|
| Fast 自身风险 | 10.57 / 37.63 | 57.9% | 才能先 Fast 后按需 Exact |
| Fast 风险 + 两路线 CD 差 | 9.98 / 35.19 | 61.8% | 得先拿到每例 Exact，适宜离线诊断 |
| Exact 自身风险 | 8.87 / 30.60 | 64.6% | 先执行 Exact，再拒绝部分样本 |

旧 GPU 批 32 的 0.524 ms/例是网络路径；581.15 ms 来自 3 次面元计时均值加单例修正头；116.8 ms 是 `0.524 + 0.2 × 581.15` 的估计。**不能把 9.98 与 116.8 ms 作为同一部署方案的全量精度和速度。** 放行组均值不包含回退预测；Exact 也可能失败。要逐样本运行真实决策并汇总最终误差、缺答率、超差漏报、时延分位和吞吐。分别测新几何与固定几何扫角、批 1/32/64/256、前向与 VJP，含剖分、传输、特征、护栏、重算。没有同任务的 RANS 成本基线，不能给出可靠加速比。

## 4. 半模计算效率：按任务选择优化点

**同一网格多工况优先批量 Fast；新布局优先降低重复剖分；本机大规模制标优先看伴随。** 不能把批吞吐当成一架新飞机的交付延迟。以下均为本机实测或明确标出的估算，不是对 RANS 求解器的加速倍数。

### Fast：单例、吞吐和梯度

RTX 5060，PyTorch 2.13.0+cu132，CPU 4 线程。v8 Gmsh 矩形 NACA 0010 半模，目标 1,050、实际 1,328 面，α=5°、M=0.25、Re=2×10⁶。Stage C 第 0 折 v3-Sat 修正头与 D1-Swap 代理（SHA-256 前缀 `12fed4fba151`、`30aa58f3f7bf`），恢复 Fast 信任和风险护栏。计时前预热，逐次 CUDA 同步，21 次。输入顶点和拓扑驻留 GPU，每次重建几何，FP32 前向含护栏；VJP 列含前向和一次总 CD 对顶点的反传，权重冻结。绕开有问题的训练搬运路径，显式半模系数 2。只评速度，旧权重在新网格上的精度和告警有效性未验证。

| 批量 | 整批前向 P50 / P95 (ms) | 前向摊销 (ms/例) | 前向 + CD VJP (ms/例) | VJP 额外峰值分配 (MiB/批) |
|---:|---:|---:|---:|---:|
| 1 | 20.69 / 22.05 | 20.69 | 48.12 | 29.6 |
| 8 | 20.16 / 20.61 | 2.52 | 5.77 | 241.1 |
| 32 | 33.25 / 33.81 | 1.04 | 2.23 | 962.4 |
| 64 | 56.95 / 58.31 | 0.89 | 1.90 | 1904.7 |

本表重复同一网格和工况，代表等长批的计算成本，不含排队、异构补齐或回退。B8 与 B1 整批延迟接近，适合小批交互；B64 提高吞吐但一批仍需约 57 ms。显存为相对调用前的 PyTorch 活跃分配增量，不是设备总占用。

**前处理**：单翼剖分中位 47.49 ms（7 次），构邻接、连通部件及上传 2.41 ms；已有 NumPy 网格到 CPU 载荷和告警共 23.11 ms（已含 2.41 ms）。逐次重剖分的单例约 70.6 ms，系两段中位数之和。另对 [freeAss 输入](../../cases/freeass_showcase) 每架剖分一次，鸭翼 2,088 面 / 2.63 s，T 尾 2,476 面 / 3.42 s，盒式联翼 2,238 面 / 4.71 s，仅含建网格。三者不代表全库分布。优先按几何和配置复用已有网格、拓扑及上传结果；走固定拓扑改型时重新计算与坐标有关的量。跨迎角不能复用风轴统计。

### 白盒与离线制标：主要时间花在哪

同一网格、同一工况，CUDA 装配、自动选择 CPU 稠密求解，本机无 Triton。两次独立进程的固定尾迹首次调用约 15.1 s，预热后一次 0.714 s。另一进程先跑自由尾迹，首次也达 16.79 s。应将初始化归入冷启动成本，常驻工作进程；未单独归因到具体初始化组件。建面元模型约 0.109 s（3 次中位），不包含在下列求解时间中。

- 涡线自由尾迹热态新装配 1.80–1.85 s；同机同 M 复用静态算子 1.20–1.21 s，约省三分之一。均为 4 步、L1 通过，关闭 L2 诊断。重复同一点验证缓存，三系数差 <6×10⁻¹⁵；不同工况的总体命中率未测。[预计算](../../tools/neural/precompute_engine.py) 546、658–671 已按几何和 M 组织复用，不要把这项收益重复计入。
- 冻结末态尾迹的 CL、CDp、CMy 三项梯度另耗 **23.54 s**（两次中位）。[exact_bridge.py](../../panel/neural/exact_bridge.py) 646–652 三次求导共用前向，但仍分别执行弱双层反传。[实测剖析](../../models/rans_head/20261222_half_efficiency/adjoint.json) 记录 3 次壁面和 3 次尾迹反传，扣掉并行重叠后的区间并集 **21.17 / 23.58 s（89.8%）**。这是同步包围的墙钟时间，含等待和调度，不能解释为纯 GPU 核时间。
- [非 Triton 路径](../../panel/p1_assembly_torch.py) 307–376 在 64×512 分块内反复调用自动微分。输入半模 1,328 面，壁面反传实际遍历 2,656×2,656 源/目标面，每个载荷约 252 个壁面块和 66 个尾迹块。若只需要前向标签，先按需生成，保留后续梯度补算能力。若必须监督三项梯度，先在训练节点实测现有 Triton 路径，再评估多右端复用与分块；不要把本机 23.54 s 用作远程预算。Fast 的单次 CD VJP 与三项白盒梯度不是相同工作量。

### 神经与训练路径：优先级

1. **已实测：同一次 forward 内共享展向统计。** [features.py](../../panel/neural/features.py) 849、961 对同一几何和迎角算两次 `_spanwise_section_stats_v3`，包括两张每面 16×12 的权重表。仅在基准进程中复用本次结果，B1 前向 20.69→17.20 ms（−16.9%），含 CD VJP 48.12→41.31 ms（−14.2%）；B64 整批前向 56.95→50.80 ms（−10.8%）。四档载荷、Cp、Cf 最大绝对差均为 0，梯度相对 L2 差 ≤5.56×10⁻⁷。仅为候选方案，未改生产代码；正式接入宜显式传递同一计算图内的中间结果，避免跨调用缓存和保留旧梯度图。
2. **静态发现：减少同步和填充。** [训练拼批](../../tools/neural/training_common.py) 909–939 按最大面数补齐，建议按面数和部件数分桶。评估 1408 行每例 `.item()`、[传感器](../../panel/neural/sensors.py) 153–206 的多次有效数读取，以及特征里的 `bool(mask.any())` 会迫使 GPU 标量回到主机。优先批量归约和搬运，先测真实异长批，再决定是否改算子。训练步涉及三次带高阶图的 VJP 和交换损失，不能按上表推算训练时长。
3. **部署预算**：按真实工况测命中、告警与最终返回结果。即使回退率仅 1%，若每个回退都要 1.8 s 新装配，串行均摊仅面元部分就增加 18 ms/例，已大于 B64 的 0.89 ms。此为敏感性估算，未测调度、拒算与回退后的误差。

### 效率复现

[测速脚本](../../tools/neural/benchmark_half.py) 依赖 v8 开发工作区，结果在 [Fast](../../models/rans_head/20261222_half_efficiency/fast.json)、[白盒](../../models/rans_head/20261222_half_efficiency/solver.json)、[整机剖分与热启动](../../models/rans_head/20261222_half_efficiency/profile.json)、[伴随区间](../../models/rans_head/20261222_half_efficiency/adjoint.json)。早期 profile 的分项区间有重叠，比例以 adjoint 为准。用 myml 环境在仓根执行；权重路径指向训练节点对应仓根的已有文件，也可用 `--stdin-tar` 按头、代理顺序流式传入两个 best.pt。不要覆盖已有输出。

```powershell
python -m tools.neural.benchmark_half --case fast --iters 21 --batches 1 8 32 64 --head models/rans_head/20261221_stage_c_saturation_guards/route_c_v3_sat/fold_0/best.pt --surrogate models/panel_surrogate/20261221_surrogate_v3_sat_cv5/route_d1_v3_sat/fold_0/best.pt --out models/rans_head/half_speed_replay/fast.json
python -m tools.neural.benchmark_half --case solver --out models/rans_head/half_speed_replay/solver.json
python -m tools.neural.benchmark_half --case profile --out models/rans_head/half_speed_replay/profile.json
```

## 5. 执行顺序与复现

1. 先修半模元数据、选模、投影和 Gmsh 会话。冻结几何、域、参考量、实际投影和源码签名，按影响范围失效缓存；不因神经拼批修复就重算所有白盒解。
2. 锁定真实轮廓和部件分区，补完四项工程验证。先用少量未见几何贯通原始场 → 分片 → 建库 → 拼批 → 短训 → 恢复 → 推理，验证后再扩库。
3. 预注册各用途的 MAE、尾差、覆盖率和耗时上限。在相同整机参考量下同时验收壁面及载荷，按源、构型、工况报告。梯度分别核验固定拓扑自差分、冻结尾迹教师、独立高保真成对改型。对称面点只允许切面内扰动，重剖分后另验优化收益。Gmsh 离散拓扑变化没有被顶点 VJP 微分。

在仓根用指定 myml 环境，须具备本次 v8 工作区实现；仅检出 c789b5b 不含新网格器。输出必须使用新的实验路径。独立合成对照和求解无需外部数据：

```powershell
& 'C:/Users/zyx20/anaconda3/envs/myml/python.exe' -m tools.neural.audit_half_rans --case all --out models/rans_head/half_replay/metrics.json
```

可追加 `--samples models/rans_head/20261222_gmsh5_half_curv_v8/remote_rans_v8_samples.json` 重放五个缓存半模（SHA-256 前缀 `fdf337d604e9`，坐标和 Cp 仅保留五位小数）。[脚本](../../tools/neural/audit_half_rans.py) 为观测探针，不将运行成功视为达标。本次分开运行 contracts 与 solve，见 [契约结果](../../models/rans_head/20261222_half_review/contracts.json)、[求解结果](../../models/rans_head/20261222_half_review/loads.json)。工作区文件 SHA-256 前缀：网格器 `b05594523368`、配置 `0409f2254208`、特征 `14221cdeedd0`、拼批 `fc53979f1048`、代理训练 `646623b47e50`、统一库 `eebb95b4a47e`。

历史汇总位于 `models/rans_head/{20261220_features_v3_cv5,20261221_stage_c_saturation_guards}/cv5_oof_summary.json` 与后者的 `stage_c_audit_summary.json`。数据和结果按仓库规则不纳入 Git。本次未重训、未读取官方测试标签。现有 universal_mesher、dpanel_solver_config、neural_p0_contracts、neural_rans_schema、neural_external_adapters 共 30 项测试通过，未覆盖本文全部反例。此前审计基线与旧复现命令可用 `git show 2b364d1:verification/neural/README.md` 查阅；原固定尾迹拒绝、真实测点、缓存校验和部件传递已有修复，本文所列是当前路径的独立核验。

---

## 6. 修复后复核（2026-12-22，`20261222_half_exact_envelope_v8`）

针对第 1–4 节全部 P0/P1 半模契约、投影分歧、串列翼特征串扰、`Gmsh` 会话安全与外包络几何保真问题已完成本地修复与独立复测（**尚未启动任何批量数据集预计算或训练**）：

| 复审项 | 修复前 | 修复后实测（[audit_contracts_and_solve.json](../../models/rans_head/20261222_half_exact_envelope_v8/audit_contracts_and_solve.json)） |
|---|---|---|
| 半模系数跨设备传递与侧力抵消 | `_to_device` 丢 `symmetry_factor`、`force[:,1]` 翻倍 | `collated` / `device` / `diff` 均为 `[2.0]`、载荷一致、`force_y == 0.0` |
| `evaluate_surrogate` 复制目标（`has_vjp=True`） | `CL 0.20543 / CDp 179.73 cts / CMy 0.03484` | `False` / `True` / 混批均全为 **`0.0`** |
| `Dual-P1` vs `unified_db` 投影 | 退回 7 点求积，`RMS 0.02949 / max 0.22386` | 均真实执行 `dual_p1`、`fallback_used=false`、**`RMS 0.0 / max 0.0`**（独立积分 `loads_proj`） |
| 串列翼 `features_v3` `component_id` 隔离 | 前翼 `Re_s 1.344e6 -> 2.838e6` | `dx=1.5` 与 `3.0` 前翼 `Re_s` 均为 **`253297.53`**、驻点 `0.11588`（垂尾轴交换安全、同前向 `section_stats` 复用） |
| 精确外包络（`rect`/`delta65` × 3 档） | 矩形 `span 1.045 / area 1.030`，三角 `span 0.975` | 6/6 **`span_ratio == 1.0`、`projected_area_ratio == 1.0`、`pct_ar_gt_15 == 0.0%`**（`delta65 max_ar=5.71..10.97`） |
| `Gmsh` 会话安全、线程锁与 `y=0` 捏合边 | 调用者模型被 `gmsh.clear()` 清除 | **`caller_model_preserved == true`**；每几何锁 + PID/UUID 临时文件；12/12 随机 `freeAss` 水密且 **`y0_pinch_edges == 0`** |
| 矩形翼 3 档求解与测速 | — | 固定 3/3、自由 3/3 通过，积分与 `state` 差 `<1e-15`；RTX 5060 `fixed_warm 670.1 ms`、`free_cached 1248.7 ms`、三载荷白盒伴随 `21.71 s` |

- 复现命令：
  ```powershell
  & 'C:/Users/zyx20/anaconda3/envs/myml/python.exe' -B -m tools.neural.audit_half_rans --case all --out models/rans_head/half_exact_replay/audit.json
  & 'C:/Users/zyx20/anaconda3/envs/myml/python.exe' -B -m tools.neural.verify_half_curv_v8_freewake --compact --samples-cache models/rans_head/20261222_gmsh5_half_curv_v8/remote_rans_v8_samples.json --out models/rans_head/half_exact_replay
  ```
- 产物与可视化（`models/rans_head/20261222_half_exact_envelope_v8/`）：`fig1_bwb_half_curv_v8.png`（注：因 `.58` 尚未同步新代码，BWB 与 `Double-Delta` 样片显式回退至修复前缓存）、`fig2_deltas_wings_half_curv_v8.png`、`fig3_freeass_random_families_v8.png`、`fig4_freewake_4metrics_v8.png`、`solver_bench.json`、`v8_freewake_verification_report.json`。受影响回归测试集 **`85/85`** 全过。

---

## 7. 统一纯几何网格入口与跨族鲁棒性复核（2026-12-23，`20261223_unified_geom_mesher_v9`）

在 `v8` 基础上彻底移除 5 处非几何信息依赖，所有 5 大 RANS 数据集与全部 13 族 `freeAss` 均通过单一纯几何入口 **`mesh_geometry_universal(Geometry3D)`**（配置 `rans_smoothing_v9` / `gmsh5_unified_geom_v9`）：

1. **已消除的非几何依赖**：① 拆分式网格入口收拢为单一 `mesh_geometry_universal(Geometry3D)`（旧包装函数仅作坐标转发）；② 移除 `Double-Delta` 上游 `kink_y = bw2_frac * y_max` 提示，改为窗口化割线折角自动检测；③ 移除 `target_faces_single`/`target_faces_multi` 双预算键，统一为单一 `base_target_faces: 1350`（schema 显式拒绝旧双键）；④ `freeass_spec_to_geometry3d` 彻底剥离 `parent`/`tip_parent`/`type`/`sym`/`role`/`family`/`reference_chord`/`scale_m` 与 `declared_te_polylines`；⑤ 移除垂尾人工 `te_bevel`（全构型锐后缘 `closed_te=True`）。
2. **网格效率与鲁棒性升级**：单翼引入各向异性展向度量（`span_anisotropy_max=1.75`）、`collar_te_rows=3`（`collar_depth_h_ratio=1.28`, `collar_max_chord_frac=0.19`）与外 15% 展长翼尖加密（`tip_refine_factor=0.58`）；多体采用自动 `y=0` 镜像补全（仅对 `y_cent < 0` 镜像以避免右半域重复共面切片）、顺序二元 `occ.fuse`、无全局机身下限的逐实体精细 3D 尺寸场及纯几何面积预算保护；`automatic_wake.py` 新增凸脊+竖向尾翼纯几何自动尾缘过滤、最长连续 `y`-单调壁面边子链裁剪与逐组桥接回退；`exact_bridge.py` 修复冻结 dataclass 上 `object.__setattr__` 赋值。

### 四项实验战役实测结果

| 战役 | 指标 | `v9` 实测结果 |
|---|---|---|
| **1. 零标签与跨源不变性** | 5 架 `freeAss` 篡改全部非几何标签（`family/geom_id/scale_m/ref_*/role/parent/tip_parent/sym/type`） | **`5/5` `bitwise_identical=True`、`watertight=True`** |
| **1. 自动折点检测** | `Double-Delta`（零 `kink_y` 提示） | `200401-6NM` 误差 **`0.002%` span**（`6.618 vs 6.6185`）；`10040101SU` **`0.253%` span**（`6.918 vs 6.880`） |
| **2. 10 构型 × 5 档网格收敛**（`mesh_scale ∈ [1.32..0.64]`） | 默认档 `CL` 误差 vs 最细 `0.64` 档；尾迹组数稳定性 | `PROWIM` `7.20% →` **`1.30%`**（`p95_AR=3.95`）、`OptiWing3D 1.48%`、`Delta_65 0.00%`、`Delta_75 0.07%`、`Double_Delta 0.20%`、`BWB_geom_033 0.46%`（`p95_AR=2.98`）、`BWB_geom_949 0.09%`、`freeAss_canard` **`grp=[4,4,4,4,4]`**（`5.50%`）、`freeAss_box` **`[3,3,3,3,3]`**（`3.88%`）、`freeAss_ttail` **`[3,3,3,3,3]`**（`1.64%`）。*注：`Delta_65/75` 在 `α=12°` 下 `nonlinear_success=True, kutta_ok=True, pressure_kutta_rms=2e-13`，仅 `opt_ok=False` 记 `fixed_kutta_failed`。* |
| **3. 39 架 13 族 `freeAss` 压测** | 水密性 / 固定尾迹 / `AR>15` / 次翼弦向分辨率 | **`39/39` 水密**（`y0_pinch_edges=0`, `min_y ≥ 0`）；固定尾迹 **`36/39`**（诚实记录 3 例边界：`twin_fuselage_s211/s312` H 尾封闭框架撞尾迹、`canard_layout_s323` `fixed_nonlinear_failed`）；`AR>15` 中位 **`0.00%`** / 均值 **`0.0417%`**（vs `v8 1.00%`）；次翼 `ppc` 中位 **`6.73`**（vs `v8 2.60`） |
| **4. 自由尾迹四项工程指标** | ① `-5°..20°` L1；② 核半径 `0.035/0.05/0.075` 极差；③ 耗时；④ 13 族相关性 | ① **`18/36 (50.0%)`**（vs `v8 9/24 = 37.5%`：`Delta_65 6/6, OptiWing3D 5/6, canard 4/6, ttail 2/6, box 1/6, BWB_033 0/6 [iters=25]`）；② `BWB 0.12%`、`Delta_65 0.002%`、`canard 0.46%`；③ 中位 `freeAss` 剖分 `2.523 s` / 固定 `3.154 s` / 自由 `48.648 s`（RTX 5060 单翼 `1508` 半面 `fixed_warm 875.7 ms`, `free_cached 1272.2 ms`, 三载荷伴随 `27.9 s`）；④ 13 族固定 vs 自由 `CL corr =` **`0.8914`**（`free 4/12` 达 L1） |

- **复现命令**：
  ```powershell
  & 'C:/Users/zyx20/anaconda3/envs/myml/python.exe' -B -m tools.neural.audit_half_rans --case all --out models/rans_head/v9_replay/audit.json
  & 'C:/Users/zyx20/anaconda3/envs/myml/python.exe' -B -m tools.neural.benchmark_half --case solver --out models/rans_head/v9_replay/solver_bench.json
  & 'C:/Users/zyx20/anaconda3/envs/myml/python.exe' -B -u -m tools.neural.study_unified_mesher_robustness --out models/rans_head/v9_replay
  ```
- **产物与图表**（`models/rans_head/20261223_unified_geom_mesher_v9/`）：`audit_contracts_and_solve.json`、`solver_bench.json`、`v9_robustness_report.json`、`fig1_unified_single_body_v9.png`、`fig2_unified_freeass_13families_v9.png`、`fig3_grid_convergence_10geoms_v9.png`、`fig4_freewake_4metrics_v9.png`。受影响回归测试集 **`95/95`** 全过（`test_automatic_wake.py` + `invariance` 修复后复测 `14/14` 全过）。**尚未启动任何批量数据集预计算或神经网络训练。**
