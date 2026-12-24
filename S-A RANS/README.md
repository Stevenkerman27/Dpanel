# Multi-Wing Pure-Airframe S-A RANS Pipeline (STAR-CCM+ -> DPanel)

Turnkey preparation, batch automation, and DPanel ingestion pipeline for **23 `freeAss` multi-wing/strut geometries × 4–5 flow states = 100 S-A RANS snapshots**.

## Strict Conventions

- **Positive-`y` symmetric half-model (`y >= 0`)**:
  - `half_model=True, symmetry=True, symmetry_factor=2.0`.
  - `y = 0` is an analytical **Symmetry** plane (`|y| < 1e-5 * c_ref`, `|n_y| > 0.999`), **NOT** a wet wall.
  - Wet-wall surface CSV exports strictly `Airframe_Wall` faces (`x, y, z, area, nx, ny, nz, Cp, Cf_x, Cf_y, Cf_z`).
  - Integrated loads `(CL, CD, CM_y)` are **full-aircraft** normalized by `(ref_area, ref_chord, ref_point)` using `symmetry_factor = 2.0` (`CL = 2 * F_L_half / (q_inf * S_ref_full)`).
- **Pure airframe CFD**: all actuator disks (`component type == 2`) are stripped before CAD lofting, `.step` export, and DPanel surface meshing.
- **Pure 5-fold CV split**: strictly grouped by `geom_id`, zero separate holdout `test` split:
  - **All 23 geometries / 100 snapshots** directly assigned to `cv_fold` in `0..4` (`split="fold_0".."fold_4"`, 4–5 geometries / 17–22 snapshots per fold).
- **Family note (`detached_tandem`)**: `D:/3D/Projects/freeAss` `ARCHETYPE_FAMILIES` does not contain `detached_tandem`. Slots `A06` and `A07` transparently use `canard_layout` (closest forward+aft two-wing archetype) with `requested_family="detached_tandem"`, `actual_family="canard_layout"`, and an explicit `substitution_note` in `manifest_100_cases.json`.

## Campaign Regimes (100 Snapshots)

| Regime | Count | Families (geoms) | AoAs (deg) |
| --- | ---: | --- | --- |
| A | 35 | `canard_layout` (3), `three_surface_layout` (2), `detached_tandem`→`canard_layout` (2) | `[-2, 4, 10, 15, 19]` |
| B | 24 | `conventional_wing_prop` clean (2), `t_tail_layout` (2), `v_tail_layout` (2) | `[0, 6, 13, 18]` |
| C | 24 | `strut_braced_multi_prop` clean (3), `box_joined_wing` (3) | `[0, 5, 11, 16]` |
| D | 17 | `twin_boom_bridge` (2: 1×5 + 1×4), `twin_fuselage` (2: 2×4) | `[-2,4,10,15,19]` / `[0,5,11,16]` |

Flow states are sampled deterministically via scrambled Sobol (`random_base2`) over `M in [0.18, 0.58]` and `Re_c in [1.5e6, 1.2e7]` with exact Sutherland ideal-gas SI states (`mu_ref=1.716e-5 Pa·s, T_ref=273.15 K, S=110.4 K, gamma=1.4, R=287.058 J/(kg·K), T_inf=288.15 K`).

## Files

- `generate_multiwing_campaign.py` — samples `freeAss` geometries (read-only), strips props, exports positive-`y` B-Rep `.step` (`occ.addBox` + `occ.intersect`), builds DPanel `y >= 0` surface meshes (`_dpanel_half.npz`), and writes `manifest_100_cases.{json,csv}`.
- `macros/RunSaRansCase.java` — parametric STAR-CCM+ Java macro (`R = 40 * c_ref` half-dome farfield, polyhedral + prism layer mesh for `y+ ~ 1`, coupled ideal-gas + Sutherland + `SA-RC` + All-y+, Cauchy asymptotic stopping on `CL` & `CD`, exports `<case_id>_loads.json` & `<case_id>_wall_surface.csv`).
- `run_starccm_batch.py` — shardable batch runner (`--manifest`, `--cases`, `--shard i/N`, `--np`, `--starccm-exe`, `--resume`, `--dry-run`).
- `ingest_to_dpanel.py` — validates completed runs via 6 physical sanity gates and returns `AeroCaseSpec` records ready for `tools.neural.precompute_engine`.
- `geometries/` *(gitignored)* — 23 `.step` solids and 23 `_dpanel_half.npz` meshes.
- `results/` *(gitignored)* — STAR-CCM+ outputs (`<case_id>/<case_id>_{loads.json,wall_surface.csv}`).

## Commands

```powershell
# 1. Generate all 23 STEP/NPZ files and manifest_100_cases.{json,csv}
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B "S-A RANS/generate_multiwing_campaign.py"

# 2. Preview STAR-CCM+ commands (auto-detects local Windows STAR-CCM+ 2602 install)
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B "S-A RANS/run_starccm_batch.py" --shard 0/5 --np 16 --dry-run

# 3. Execute locally or on CFD cluster (resumable)
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B "S-A RANS/run_starccm_batch.py" --shard 0/5 --np 16 --resume

# 4. Validate & ingest completed runs into DPanel AeroCaseSpec records
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B "S-A RANS/ingest_to_dpanel.py"

# 5. Fast pipeline unit tests (< 3s)
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B -m pytest test/test_sa_rans_pipeline.py -v
```

## 6 Physical Ingestion Gates (`ingest_to_dpanel.py`)

1. Cauchy asymptotic convergence (`converged_cauchy == True`, both `CL` & `CD` satisfied).
2. Wall resolution (`mean(y+) <= 3.0`).
3. Subsonic validity (`q0.995(M_loc) < 0.95`).
4. Wet-wall CSV re-integration vs reported `(CL, CD, CM_y)` within `2%` (`symmetry_factor=2.0`, auto-detects fluid-outward vs solid-outward normal sign and records `normal_flipped`).
5. Skin-friction tangency (`Cf · n ~ 0`: weighted RMS `<= 5e-4` and relative RMS `<= 0.05`).
6. Load-preserving projection onto `<geom_id>_dpanel_half.npz` via `panel.neural.sensors.project_surface_rans_to_panel` (re-integrated projected loads within `2%`).
