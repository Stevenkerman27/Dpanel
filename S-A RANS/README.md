# Multi-Wing Pure-Airframe S-A RANS Pipeline (STAR-CCM+ 2602 -> DPanel)

Turnkey gap-filling DoE, meshing, batch automation, and DPanel ingestion pipeline for **25 `freeAss` multi-wing/multi-body geometries × 4 AoAs = 100 S-A RANS snapshots**.

## Strict Conventions & Physics Specs

- **Positive-`y` hemispherical half-model (`y >= 0`)**:
  - `half_model=True, symmetry=True, symmetry_factor=2.0`.
  - Hemispherical outer boundary (`R_far = max(30 * c_ref, 15 * airframe_extent)`) = `Freestream` BC; `y = 0` plane = `Symmetry` BC (`mean(|n_y|) > 0.999`).
  - Wet-wall surface CSV exports strictly `Airframe_Wall` faces (`x, y, z, area, nx, ny, nz, Cp, Cf_x, Cf_y, Cf_z`).
  - Integrated loads `(CL, CD, CM_y)` are **full-aircraft** normalized by `(ref_area, ref_chord, ref_point)` using `symmetry_factor = 2.0`.
- **STAR-CCM+ `2602 (21.02.007-R8)` Solver & Meshing Specs**:
  - Segregated ideal-gas flow (`SegregatedFlowModel` + `SegregatedFluidEnthalpyModel`) + Sutherland viscosity + Spalart–Allmaras (`SaTurbModel` with curvature correction + `SaAllYplusWallTreatment`).
  - Target **`y+ = 1.0`** wall-resolved viscous-sublayer prism stack (`PrismStretchingOption.Type.WALL_THICKNESS` locking `prism_first_layer_thickness_m = 2 * 1.0 * y_plus1_centroid`, 14–28 adaptive layers, stretch `1.30`, total thickness `≈ 1.05 * δ99`, default outer-layer corner chopping kept enabled).
  - **Quad-Dominant (`QUAD`) + Parallel (`PARALLEL`) + Polyhedral (`EnhancedConformality`)** volume mesh with lean curvature (`24` pts/circle), `10°` wake spread angle, one-sided coarsening recalibration (`target_cells <= 900,000`), and hard **`< 3,000,000` cell cap**.
  - Startup robustness: `k = 0` runs a 60-step `FIRST_ORDER` viscous-sublayer ramp (`URF v=0.40→0.55, p=0.15→0.22, E=0.65→0.75, SA=0.50→0.65`) with `BadCellRobustnessTreatment=true` and `DynamicLocalUrf=true` before switching to strict `SECOND_ORDER` for all monitored iterations.
  - Convergence & averaging: unified DPanel L1 sliding-window-mean stopping (`CL <= 1e-3, CD <= 1e-4, CM_y <= 5e-4` across 4 sliding 50-step windows) with 50-step window-averaged loads and automatic 5-sample surface phase averaging when needed.
  - Pre-Boolean named routing + `verifyWetWallPhysicalArea` SI meter unit check (`Geometry.OCCTargetUnit="M"` in STEP export).
  - Runtime config is passed cleanly via `DPANEL_CASE_PROPS` UTF-8 `.properties` file (not `-D` CLI flags, which `starccm+` rejects); Windows launcher auto-resolves `star/bin/starccm+.bat` with `-graphics mesa` in `--mesh-only` mode and `--np 14` CPU cores.
- **Pure airframe & pure 5-fold CV**: all actuator disks (`type == 2`) are stripped prior to CAD/meshing. All 25 geometries / 100 snapshots are assigned strictly by `geom_id` to `fold_0..fold_4` (**5 geometries / 20 cases per fold**, zero separate holdout `test`).

## Gap-Filling DoE (`doe_gap_sampler.py`, `doe_gap_report.json`)

Two-stage **Conditional MaxPro** (Joseph, Gul & Ba 2015, *Biometrika*) conditioned on the existing 13,234-case single-body RANS database $\mathcal{D}_0$ + **DPanel Fixed-Wake + 3D Göthert Subcritical Envelope** (`q0.98(M_loc) <= 0.90`):

- **10 multi-component families**: `canard_layout` (3), `three_surface_layout` (3), `conventional_wing_prop` (2), `conventional_center_prop` (2), `t_tail_layout` (2), `v_tail_layout` (2), `strut_braced_multi_prop` (3), `box_joined_wing` (3), `twin_boom_bridge` (3), `twin_fuselage` (2).
- **Void coverage**: `25/25` multi-component (`I_wake > 0.09`), `25/25` `AR > 5` (`5.19..14.23`, median `8.52`), `48` cases at $M \ge 0.50$ (`24` at $\alpha < 2^\circ$), `52` cases at $\log_{10} Re \le 6.25$.
- **Honest limit**: `B03` (`M=0.502, α=4.5°`) has predicted `q0.98(M_loc) = 0.912` (still below the `0.95` shock gate); sharp-LE nose triangles (`<0.5%` area) can spike inviscid `q0.995` (e.g. `D01` `1.539`), re-checked by actual RANS `q0.995(M_loc) < 0.95` at ingestion.

## Verified `D01` Wall-Resolved `y+ = 1.0` Run (`979,458` Cells, `17` Layers, `10°` Wake Spread)

| AoA | Iters (L1) | `CL` | `CD` (`p` / `f`) | `CMy` | `mean(y+)` | `q99(y+)` | `y+ < 1` | `buf [3,30]` | `q995(M)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `-2.5°` | `640` (`true`) | `+0.05504` | `0.05874` (`0.04599`/`0.01275`) | `+0.45064` | `0.806` | `1.23` | `86.7%` | `0.43%` | `0.7195` |
| `0.0°` | `560` (`true`) | `+0.28190` | `0.05294` (`0.03914`/`0.01379`) | `+0.61793` | `0.838` | `1.40` | `86.9%` | `0.52%` | `0.7322` |
| `+3.0°` | `540` (`true`) | `+0.55267` | `0.05830` (`0.04424`/`0.01407`) | `+0.76480` | `0.841` | `1.45` | `88.3%` | `0.55%` | `0.8024` |
| `+5.5°` | `480` (`true`) | `+0.78368` | `0.07224` (`0.05841`/`0.01382`) | `+0.83599` | `0.828` | `1.45` | `92.3%` | `0.55%` | `0.8868` |

All 4 snapshots pass all 6 ingestion gates (`accepted=4, rejected=0`, re-integration error `<= 0.59%`, `Cf · n` RMS `~2.5e-14`, 7-pt quadrature projection error `~5e-12`).

## Files

- `doe_gap_sampler.py` / `doe_gap_report.json` — Conditional MaxPro two-stage sampler and quantified void-filling report.
- `generate_multiwing_campaign.py` — samples `freeAss` (read-only), exports meter-scaled positive-`y` blunt-TE `.step` + sharp-TE DPanel `_dpanel_half.npz`, supports `--refresh-steps-only` and `--refresh-prism-only`, writes `manifest_100_cases.{json,csv}`.
- `plot_campaign_audit.py` — renders `meshes/doe_coverage_audit.png` and `meshes/dpanel_25_geometries_gallery.png`.
- `plot_yplus_audit.py` — renders 3D/histogram/spanwise `WallYplus` distribution audit PNG & JSON.
- `plot_fold0_rans_audit.py` — renders S-A RANS vs DPanel Fixed-Wake polar & surface field comparisons.
- `macros/RunSaRansCase.java` — STAR-CCM+ `2602` macro supporting `--mesh-only` (audit JSON + `_meshed.sim` + 4× 1600×1000 PNG views) and `--use-meshed-sim` multi-AoA warm-start solving with per-face `WallYplus` export.
- `run_starccm_batch.py` — resumable batch launcher (`--mesh-only`, `--use-meshed-sim`, `--mode by-geometry|per-case`, `--geoms`, `--fold`, `--shard i/N`, `--np 14`).
- `ingest_to_dpanel.py` — 6 physical sanity gates (`converged_l1`, `mean(y+) <= 2.0` & `area_frac(3 <= y+ <= 30) <= 5%`, `volume_cell_count <= 3,000,000`, `q0.995(M_loc) < 0.95`, 2% wet-wall force re-integration, `Cf · n ~ 0`, load-preserving projection).

## Commands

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

**Hybrid mode** is optimal: run the deterministic `by-geometry` warm-start script (`run_starccm_batch.py --use-meshed-sim --resume --np 16`) for execution (zero LLM token cost, exact reproducibility, automatic 6-gate triage into `batch_status.json`/`failed_cases.json`), and invoke a subagent on-demand **only** to diagnose specific failures listed in `failed_cases.json`.
