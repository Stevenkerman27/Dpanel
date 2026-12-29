# Multi-Wing S-A RANS Pipeline (STAR-CCM+ 2602 → DPanel)

`manifest_100_cases.json` 是 25 架 × 4 迎角的关桨计划。新补点走 `rans_ops.py sample`，带桨构型默认生成同一盘区网格的关/开桨对。已通过审计和进入训练的数量见 [状态](../STATUS.md)，复核与实验入口见 [§11](../verification/neural/README.md#rans-coverage)。

## Strict Conventions & Physics Specs

- **Positive-`y` hemispherical half-model (`y >= 0`)**:
  - `half_model=True, symmetry=True, symmetry_factor=2.0`.
  - Hemispherical outer boundary (`R_far = max(30 * c_ref, 15 * airframe_extent)`) = `Freestream` BC; `y = 0` plane = `Symmetry` BC (`mean(|n_y|) > 0.999`).
  - Wet-wall surface CSV exports strictly `Airframe_Wall` faces (`x, y, z, area, nx, ny, nz, Cp, Cf_x, Cf_y, Cf_z`).
  - Integrated loads `(CL, CD, CM_y)` are **full-aircraft** normalized by `(ref_area, ref_chord, ref_point)` using `symmetry_factor = 2.0`.
- **STAR-CCM+ `2602 (21.02.007-R8)` Solver & Meshing Specs**:
  - Segregated ideal-gas flow (`SegregatedFlowModel` + `SegregatedFluidEnthalpyModel`) + Sutherland viscosity + Spalart–Allmaras (`SaTurbModel` with curvature correction + `SaAllYplusWallTreatment`).
  - Target **`y+ = 1.0`** wall-resolved viscous-sublayer prism stack (`PrismStretchingOption.Type.WALL_THICKNESS` locking `prism_first_layer_thickness_m = 2 * 1.0 * y_plus1_centroid`, 14–28 adaptive layers, stretch `1.30`, total thickness `≈ 1.05 * δ99`, default outer-layer corner chopping kept enabled).
  - **Quad-Dominant (`QUAD`) + Parallel (`PARALLEL`) + Polyhedral (`EnhancedConformality`)** volume mesh with locked curvature (`24` pts/circle to prevent `y+ ≈ 1` prism collapse), explicit `"deg"` `5.0°` wake spread angle (`wakeSize = min(0.040 * cRef, 0.035 * lenScale) ≈ 4.0%–4.5% c_ref`, `growthRate = 1.16`), one-sided coarsening recalibration (`target_cells <= 1,000,000`), and hard **`< 3,000,000` cell cap**.
  - Startup robustness: `k = 0` runs a 90-step `FIRST_ORDER` viscous-sublayer + VDM ramp (`URF v=0.38→0.48, p=0.14→0.20, E=0.55→0.65, SA=0.50→0.60`, `BadCellRobustnessTreatment=true`, `PressureGradientInverseDistanceWeighting=true`, `DynamicLocalUrf=true`) before switching to strict `SECOND_ORDER` for all monitored iterations.
  - Convergence & averaging: 3-tier contract via `--conv-tier {dataset,precision,screening}` (default **`dataset`** = 工程建库档 `3e-3 / 5e-4 / 1.5e-3`, `30×3` window, `max_iters=580`, decoupling instantaneous `std` when `|α| >= 10°` or `prop_active=true` with automatic 8-sample phase averaging). `VirtualDiskForce/MomentReport` explicitly bind `LabCoordinateSystem`.
  - Pre-Boolean named routing + `verifyWetWallPhysicalArea` SI meter unit check (`Geometry.OCCTargetUnit="M"` in STEP export).
  - Runtime config is passed cleanly via `DPANEL_CASE_PROPS` UTF-8 `.properties` file (not `-D` CLI flags, which `starccm+` rejects); Windows launcher auto-resolves `star/bin/starccm+.bat` with `-graphics mesa` in `--mesh-only` mode and `--np 14` CPU cores.
- **Pure airframe & optional paired VDM propulsion**: the 100-case baseline strips actuator disks (`type == 2`) prior to CAD/meshing and assigns all 25 geometries strictly by `geom_id` to `fold_0..fold_4` (**5 geometries / 20 cases per fold**, zero separate holdout `test`). Paired `Prop-On`/`Prop-Off` runs reuse the exact same `_meshed.sim` with per-disk cylinder (`0.048 D`) & `5.0°` slipstream cone (`0.068 D`).

## Gap-Filling DoE (`doe_gap_sampler.py`, `doe_gap_report.json`)

Historical plan: two-stage Conditional MaxPro conditioned on **synthetic marginal anchors**, not observed joint coverage; fixed wake was used only for screening. Current P3 training/labeling baseline is locked to **Track 1 fixed wake** (see [docs/README.md](../docs/README.md)).

- **10 multi-component families**: `canard_layout` (3), `three_surface_layout` (3), `conventional_wing_prop` (2), `conventional_center_prop` (2), `t_tail_layout` (2), `v_tail_layout` (2), `strut_braced_multi_prop` (3), `box_joined_wing` (3), `twin_boom_bridge` (3), `twin_fuselage` (2).
- **Void coverage**: `25/25` multi-component (`I_wake > 0.09`), `25/25` `AR > 5` (`5.19..14.23`, median `8.52`), `48` cases at $M \ge 0.50$ (`24` at $\alpha < 2^\circ$), `52` cases at $\log_{10} Re \le 6.25$.
- **Honest limit**: `B03` (`M=0.502, α=4.5°`) has predicted `q0.98(M_loc) = 0.912` (still below the `0.95` shock gate); sharp-LE nose triangles (`<0.5%` area) can spike inviscid `q0.995` (e.g. `D01` `1.539`), re-checked by actual RANS `q0.995(M_loc) < 0.95` at ingestion.

## Legacy `D01` Wall-Resolved `y+ = 1.0` exports (`979,458` Cells, `17` Layers, `10°` Wake Spread)

| AoA | Iters (L1) | `CL` | `CD` (`p` / `f`) | `CMy` | `mean(y+)` | `q99(y+)` | `y+ < 1` | `buf [3,30]` | `q995(M)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `-2.5°` | `640` (`true`) | `+0.05504` | `0.05874` (`0.04599`/`0.01275`) | `+0.45064` | `0.806` | `1.23` | `86.7%` | `0.43%` | `0.7195` |
| `0.0°` | `560` (`false`) | `+0.28190` | `0.05294` (`0.03914`/`0.01379`) | `+0.61793` | `0.838` | `1.40` | `86.9%` | `0.52%` | `0.7322` |
| `+3.0°` | `540` (`true`) | `+0.55267` | `0.05830` (`0.04424`/`0.01407`) | `+0.76480` | `0.841` | `1.45` | `88.3%` | `0.55%` | `0.8024` |
| `+5.5°` | `480` (`false`) | `+0.78368` | `0.07224` (`0.05841`/`0.01382`) | `+0.83599` | `0.828` | `1.45` | `92.3%` | `0.55%` | `0.8868` |

Final-window recheck rejects 0° and 5.5° despite the old pre-averaging flags. The two remaining snapshots are usable for direct RANS supervision; both free wakes hit a wall constraint.

## Files

- `standalone_geom_sampler.py` — 18D CST, 8 multi-surface families by default (`--include-bwb` adds blended wings). `i_wake` estimates downstream span overlap discounted by vertical distance, not CFD interference. Mach and log(Re) enter the 10D selection; incidences are scheduled separately.
- `rans_ops.py` & `.agents/skills/sa-rans-manager/SKILL.md` — unified operations CLI (`status`/`sample`/`mesh`/`solve`/`audit`) and `Gemini Neon (High)` subagent SOP.
- `doe_gap_sampler.py` / `doe_gap_report.json` — legacy `freeAss`-backed Conditional MaxPro two-stage sampler and quantified void-filling report.
- `generate_multiwing_campaign.py` — samples `freeAss` (read-only), exports meter-scaled positive-`y` blunt-TE `.step` + sharp-TE DPanel `_dpanel_half.npz`, supports `--refresh-steps-only` and `--refresh-prism-only`, writes `manifest_100_cases.{json,csv}`.
- `plot_campaign_audit.py` — renders `meshes/doe_coverage_audit.png` and `meshes/dpanel_25_geometries_gallery.png`.
- `plot_yplus_audit.py` — renders 3D/histogram/spanwise `WallYplus` distribution audit PNG & JSON.
- `plot_fold0_rans_audit.py` — renders S-A RANS vs DPanel Fixed-Wake polar & surface field comparisons.
- `macros/RunSaRansCase.java` — STAR-CCM+ `2602` macro supporting `--mesh-only` (audit JSON + `_meshed.sim` + 4× 1600×1000 PNG views) and `--use-meshed-sim` multi-AoA warm-start solving with per-face `WallYplus` export.
- `run_starccm_batch.py` — resumable batch launcher (`--mesh-only`, `--use-meshed-sim`, `--mode by-geometry|per-case`, `--geoms`, `--fold`, `--shard i/N`, `--np 14`).
- `ingest_to_dpanel.py` — 6 physical sanity gates (`converged_l1`, `mean(y+) <= 2.0` & `area_frac(3 <= y+ <= 30) <= 5%`, `volume_cell_count <= 3,000,000`, `q0.995(M_loc) < 0.95`, 2% wet-wall force re-integration, `Cf · n ~ 0`, load-preserving projection).

## 新批次入口

从仓根运行，使用项目环境。例如先建一架串列翼的开关桨对照，确认求解分组，命令本身不启动 STAR：

```powershell
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B 'S-A RANS/rans_ops.py' sample --count 1 --prop-fraction 1 --aoas=-2,8 --out-dir runs/scratch/sa_multi_check
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B "S-A RANS/rans_ops.py" solve --manifest runs/scratch/sa_multi_check/manifest_standalone.json --results-dir runs/scratch/sa_multi_check/results --dry-run
```

- `--count` 为构型数，`--prop-fraction` 是候选池装桨概率，入选后每架带桨构型每角有两次求解。核对清单的实际工况数再排产。清单中的几何文件路径相对清单目录；同一族和种子稳定同折。中心盘只允许无旋等效；同一来流下按整盘计算系数，半域报告半推力。
- 无模型分歧默认按覆盖选样。用同一参数加 `--pool-only` 导出候选；重跑可传 `--scores`，格式 `{"geom_id": {"uncertainty_score": 0.4, "q98_local_mach": 0.7}}`，键替换为实际 ID。仅用训练侧预测，确保同一批参数和来流；`hybrid_active` 要求每条合格候选都有有限且总体不恒定的分歧。未提供局部马赫数记为未筛查。可传 `--anchors`：每行含 `split="train"`、`accepted=true` 和完整 `descriptors` 的 JSON 数组，来源和隔离须由生成者核实。
- `mesh` 和 `solve` 指向同一清单、网格目录；换来流/网格设置另用目录。求解仅在其余条件相同时跨迎角暖启动。自动续跑校验网格、宏、工况、收敛档与结果；无凭据的旧网格/旧结果保留，不能静默当成新配置成功，另指定空目录。旧结果仍可独立审计后入库。批量返回值非零要核查失败明细；screening 不入库。

## Historical campaign commands

```powershell
# 1. Generate 25-geom / 100-snapshot Conditional MaxPro campaign
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B "S-A RANS/generate_multiwing_campaign.py" --no-reuse-existing-geoms --screen-workers 6

# 2. Pre-solve meshing ONLY (zero CFD solver iterations)
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B "S-A RANS/run_starccm_batch.py" --mesh-only --geoms A01,C04,D01 --np 16

# 3. After user approval: warm-start solve reusing approved .sim meshes (4 AoAs per geometry)
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B "S-A RANS/run_starccm_batch.py" --use-meshed-sim --resume --np 16

# 4. Validate & ingest completed runs
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B "S-A RANS/ingest_to_dpanel.py"

# 5. Fast pipeline unit tests
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B -m pytest test/test_sa_rans_pipeline.py -v
```

## Orchestration Recommendation

Inspect the mesh and audit before solving; the production builder and training commands are recorded in [experiment_records.md](../models/rans_head/experiment_records.md).

## RANS 收敛判据与文献精度参考

### 1. 迭代收敛判据分级（对应 `RunSaRansCase.java`）

当前默认实现（`macros/RunSaRansCase.java`）采用**双层滑窗判据**：连续 `l1_window_count` 个相隔 `chunk_iters` 步的 `avg_iters` 步滑窗均值极差 `≤ tol`，且末窗瞬时标准差 `std ≤ 3 × tol`（超限时自动触发 5 采样相平均导面场）。按算力与用途分为三档：

| 档位 | `case.l1_tol_cl` | `case.l1_tol_cd` | `case.l1_tol_cmy` | 瞬时波动 `std` 与窗口建议 | 适用场景 |
| --- | ---: | ---: | ---: | --- | --- |
| **当前默认（精算基准档）** | `1e-3` | `1e-4` (`1 ct`) | `5e-4` | `std ≤ 3×tol`；`avg=50, win=4, chunk=20, max_iters=850` | 严谨基准与小批量标定；大迎角（`15°–19°`）分离脱落时易被 `std` 卡满 850 步 |
| **推荐：工程建库档（算力受限首选）** | **`3e-3`** | **`5e-4` (`5 cts`)** | **`1.5e-3`** | 附着角 `std ≤ 5×tol`；分离角（`≥ 12°`）**解耦瞬时 `std`**（仅判均值漂移 + 5–10 步相平均）；`avg=30, win=3, chunk=15, max_iters=500–600` | 误差仍远低于神经修正头全包络目标（`CL ~ 0.0056 / CD ~ 14 cts / CMy ~ 0.0043`），可省 **30%–50%** 迭代步数且提升大迎角收率 |
| **粗糙快筛底线（禁止更松）** | **`5e-3`** | **`1e-3` (`10 cts`)** | **`3e-3`** | 仅看滑窗均值漂移 + 相平均 | 可用下限；若 `CD > 10–15 cts` 或 `CL > 0.01`，低阻附着构型（总阻 `150–250 cts`）的阻力排序与 `Cp/Cf` 场将被未收敛漂移污染 |

**近壁网格与降本红线**：
- 算力紧张时，优先放宽上述停机判据、收紧 `max_iters`，或微调棱柱层（如 `20 → 14–16` 层、`prism_stretch 1.30 → 1.35`、`target_cells` `100万 → 60–80万`）。
- **严禁**为省网格而让大量壁面落入 `3 < y+ < 30` 缓冲层：S-A / All-y+ 保持 `y+ ≈ 1`（或全壁面明确走高 $Re$ 壁面函数 `y+ > 30`），否则壁面摩阻 $\mathbf{C}_f$ 系统失真会直接污染表面场训练标签。

### 2. 行业与开源数据集参考标尺

1. **主流开源三维 RANS 数据集收敛口径**：
   - 方程残差：常规工程降 **3–5 个量级**（`1e-4 ~ 1e-6`）；严格建库/伴随优化降 **6–10 个量级**（`BlendedNet` FUN3D：密度 `< 1e-5`、SA `< 1e-4`；`BlendedNet++`：密度 `< 1e-8`、SA `< 1e-6`；`SuperWing` ADflow ANK：`1e-8 ~ 1e-10`）。大迎角分离流残差常停于 `1e-3 ~ 1e-4` 平台期，须以力系数 Cauchy 滑窗与相平均为准。
   - 网格与壁面：`BlendedNet`（9–14M 单元）、`SHIFT-Wing`（~30M 自适应单元）、`SuperWing` 均以 `y+ ≤ 1` 解析黏性底层；净质量流量不平衡 `< 0.01%–0.1%`。
2. **网格/跨求解器离散度（AIAA DPW-IV / V / VI，NASA CRM 巡航）**：
   - 单求解器 3M–10M 网格相对加密极限离散误差约 **`2–10 counts`**（粗非结构网格可达 `10–20 counts`）。
   - 同组细网格下不同 RANS 求解器与湍流模型（SA / SST）之间：绝对 `CD` 标准差约 **`±6–8 counts`**（群体散布 **`10–30 counts`**），增量 `ΔCD` 可一致到 **`1–5 counts`**，`CM` 散布约 **`±0.005–0.015`**。
3. **RANS 相对风洞实验的物理误差（AIAA DPW-IV~VII、HLPW-3~5、NASA CFD Vision 2030）**：

| 气动力系数 | 巡航 / 附着流（线性区） | 高迎角 / 失速 / 强分离（HLPW） |
| --- | --- | --- |
| **`CL`** | 相对误差 **`±1%–3%`** | **`±5%–15%+`**（行业认证期望 `ΔCL,max ≤ 0.03`，固定网格 RANS 难以稳定达标） |
| **绝对 `CD`** | **`±3%–5%`**（约 **`±10–30 counts`**；含转捩/支杆/静气弹未匹配时常见 `20–50 counts`） | **`±20%–50%+`**（深失速常显著低估分离尾流压差阻） |
| **增量 `ΔCD`** | **`±5–10 counts`**（CFD Vision 2030 终极设计目标 `±1 count`） | 趋势易失真 |
| **`CM`** | 绝对误差 **`±0.01–0.03`**（相对约 `±3%–7%`） | 易发生 `pitch-break` 拐点定性偏离 |
