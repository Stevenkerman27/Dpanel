# Multi-Wing Pure-Airframe S-A RANS Pipeline (STAR-CCM+ 2602 -> DPanel)

Turnkey gap-filling DoE, meshing, batch automation, and DPanel ingestion pipeline for **25 `freeAss` multi-wing/multi-body geometries × 4 AoAs = 100 S-A RANS snapshots**.

## Strict Conventions & Physics Specs

- **Positive-`y` hemispherical half-model (`y >= 0`)**:
  - `half_model=True, symmetry=True, symmetry_factor=2.0`.
  - Hemispherical outer boundary (`R_far = max(30 * c_ref, 15 * airframe_extent)`) = `Freestream` BC; `y = 0` plane = `Symmetry` BC (`mean(|n_y|) > 0.999`).
  - Wet-wall surface CSV exports strictly `Airframe_Wall` faces (`x, y, z, area, nx, ny, nz, Cp, Cf_x, Cf_y, Cf_z`).
  - Integrated loads `(CL, CD, CM_y)` are **full-aircraft** normalized by `(ref_area, ref_chord, ref_point)` using `symmetry_factor = 2.0`.
- **STAR-CCM+ `2602 (21.02.007-R8)` Solver & Meshing Specs**:
  - Coupled ideal-gas flow + Sutherland viscosity + Spalart–Allmaras (`SaTurbModel` with curvature correction + `SaAllYplusWallTreatment`).
  - Target **`y+ ≈ 30`** log-law wall-function prism stack (`prism_first_layer_thickness_m = 2 * 30 * y_plus1_centroid`, 10–16 adaptive layers, stretch `1.25`).
  - **Quad-Dominant (`QUAD`) + Parallel (`PARALLEL`) + Polyhedral (`EnhancedConformality`)** volume mesh with hard **`< 3,000,000` cell cap** (auto-coarsens & re-meshes if exceeded).
  - Pre-Boolean named routing + `verifyWetWallPhysicalArea` SI meter unit check (`Geometry.OCCTargetUnit="M"` in STEP export).
  - Runtime config is passed cleanly via `DPANEL_CASE_PROPS` UTF-8 `.properties` file (not `-D` CLI flags, which `starccm+` rejects); Windows launcher auto-resolves `star/bin/starccm+.bat` with `-graphics mesa` in `--mesh-only` mode and `--np 16` physical cores.
- **Pure airframe & pure 5-fold CV**: all actuator disks (`type == 2`) are stripped prior to CAD/meshing. All 25 geometries / 100 snapshots are assigned strictly by `geom_id` to `fold_0..fold_4` (**5 geometries / 20 cases per fold**, zero separate holdout `test`).

## Gap-Filling DoE (`doe_gap_sampler.py`, `doe_gap_report.json`)

Two-stage **Conditional MaxPro** (Joseph, Gul & Ba 2015, *Biometrika*) conditioned on the existing 13,234-case single-body RANS database $\mathcal{D}_0$ + **DPanel Fixed-Wake + 3D Göthert Subcritical Envelope** (`q0.98(M_loc) <= 0.90`):

- **10 multi-component families**: `canard_layout` (3), `three_surface_layout` (3), `conventional_wing_prop` (2), `conventional_center_prop` (2), `t_tail_layout` (2), `v_tail_layout` (2), `strut_braced_multi_prop` (3), `box_joined_wing` (3), `twin_boom_bridge` (3), `twin_fuselage` (2).
- **Void coverage**: `25/25` multi-component (`I_wake > 0.09`), `25/25` `AR > 5` (`5.19..14.23`, median `8.52`), `48` cases at $M \ge 0.50$ (`24` at $\alpha < 2^\circ$), `52` cases at $\log_{10} Re \le 6.25$.
- **Honest limit**: `B03` (`M=0.502, α=4.5°`) has predicted `q0.98(M_loc) = 0.912` (still below the `0.95` shock gate); sharp-LE nose triangles (`<0.5%` area) can spike inviscid `q0.995` (e.g. `D01` `1.539`), re-checked by actual RANS `q0.995(M_loc) < 0.95` at ingestion.

## Pre-Solve Mesh Verification (3 Representative Meshes, Zero CFD Iterations)

| Geom | Family | Volume Cells | Wet-Wall Faces | Quad % | `\|n_y\|` | Hemi Err | Total Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A01` | `canard_layout` | 622,389 | 34,258 | 99.93% | 1.00000 | 0.27% | 115.9 s (mesh 32.7 s) |
| `C04` | `box_joined_wing` | 1,002,911 | 56,391 | 99.95% | 1.00000 | 0.28% | 131.3 s (mesh 49.0 s) |
| `D01` | `twin_boom_bridge` | 867,250 | 58,509 | 99.96% | 1.00000 | 0.31% | 135.2 s (mesh 52.0 s) |

## Files

- `doe_gap_sampler.py` / `doe_gap_report.json` — Conditional MaxPro two-stage sampler and quantified void-filling report.
- `generate_multiwing_campaign.py` — samples `freeAss` (read-only), exports meter-scaled positive-`y` `.step` + DPanel `_dpanel_half.npz`, validates `build_panel_mesh`, writes `manifest_100_cases.{json,csv}`.
- `plot_campaign_audit.py` — renders `meshes/doe_coverage_audit.png` and `meshes/dpanel_25_geometries_gallery.png`.
- `macros/RunSaRansCase.java` — STAR-CCM+ `2602` macro supporting `--mesh-only` (audit JSON + `_meshed.sim` + 3× 1600×1000 PNG views) and `--use-meshed-sim` multi-AoA warm-start solving.
- `run_starccm_batch.py` — resumable batch launcher (`--mesh-only`, `--use-meshed-sim`, `--mode by-geometry|per-case`, `--geoms`, `--fold`, `--shard i/N`, `--np 16`).
- `ingest_to_dpanel.py` — 6 physical sanity gates (`converged_cauchy`, `8 <= mean(y+) <= 110`, `volume_cell_count <= 3,000,000`, `q0.995(M_loc) < 0.95`, 2% wet-wall force re-integration, `Cf · n ~ 0`, load-preserving projection).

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
