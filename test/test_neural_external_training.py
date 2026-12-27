import csv
import json

import numpy as np
import pytest

from tools.neural import build_surrogate_library as surrogate
from tools.neural import cocoanet_io as cocoa
from tools.neural import precompute_engine as pre
from panel.automatic_wake import _unmatched_mirror_ridges


def test_mirrored_ridges_require_matching_bridge_edge_types():
    ridges = [np.array([0, 1, 2]), np.array([5, 4, 3]), np.array([6, 7, 8])]
    partner = np.array([3, 4, 5, 0, 1, 2, 8, 7, 6])
    assert _unmatched_mirror_ridges(ridges, {0: [(0, 1)], 1: [(1, 1)]}, partner) == []
    assert _unmatched_mirror_ridges(ridges, {0: [(0, 1)], 1: [(0, 1)]}, partner) == [0, 1]


def test_cocoanet_uses_native_wall_loads_and_rejects_crossed_run(tmp_path, monkeypatch):
    root = tmp_path / "cocoanet"
    g = root / "case_1"
    g.mkdir(parents=True)
    stl = g / "design_1.stl"
    stl.write_bytes(b"test shape")
    (g / "reference_area_m2.txt").write_text("4")
    (g / "mac.txt").write_text("1.5")
    wall = g / "results" / "alpha_2" / "surfaces" / "surface_farfield_body.vtp"
    wall.parent.mkdir(parents=True)
    wall.write_bytes(b"first field")
    settings = dict(case_id="1", alpha_deg=2, beta_deg=0, CL=.5, CD=.03, CMy=.4,
                    velocity_magnitude_ms=65, altitude_m=3000)
    rows = [dict(settings, run_id=r) for r in ("1", "2")]
    with (root / "dataset_samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit = tmp_path / "audit.jsonl"
    common = dict(case_id="1", path=str(wall), reference_area_m2=4, raw_mac=1.5,
                  CL_error=.01, CD_error=-.001, CMy_stl_zero_error=-.1, force_asymmetry=.001)
    audit.write_text("\n".join(json.dumps(dict(common, run_id=r)) for r in ("1", "2")))
    monkeypatch.setattr(cocoa, "_stl_vertices", lambda p: np.array([[0,-1,-.2], [2,1,.2]]))
    from tools.neural.mesh_cache import dataset_mesh_cache_dir
    cdir, _ = dataset_mesh_cache_dir(tmp_path, "cocoanet", meshing_fp="fp")
    cache = cdir / f"{cocoa.file_sha256(stl)}.npz"
    cache.touch()
    specs, failed = cocoa.build_cocoanet_specs(root, audit, {"cocoa_1_r1", "cocoa_1_r2"}, "fold_0", "fp")
    assert len(specs) == 1 and failed[0]["case_name"] == "cocoa_1_r2"
    np.testing.assert_allclose(specs[0].loads_rans, [.51, .029, .3])
    assert specs[0].ref_point == (0,0,0) and specs[0].extra_meta["moment_origin"] == "stl_origin_m"
    assert .19 < specs[0].mach < .21 and 4e6 < specs[0].reynolds < 7e6


def test_surrogate_plan_keeps_all_anchors_of_one_geometry_together(monkeypatch):
    monkeypatch.setattr(surrogate, "sample_freeass_aircraft_spec",
                        lambda family, seed: dict(geom_id=f"{family}_{seed}"))
    plan = surrogate.make_plan(["canard_layout", "t_tail_layout"], 5, [-4,4,9], [.2,.5], [4], 42)
    for idx, names in enumerate(plan["folds"].values()):
        rows = [plan["case_meta"][n] for n in names]
        assert len(rows) == 12 and all(r["fold"] == idx for r in rows)
        assert sum(r["shape_gradient"] for r in rows) == 4
    for geom in plan["geometry"]:
        assert len({r["fold"] for r in plan["case_meta"].values() if r["geom_name"] == geom}) == 1


def test_production_budget_preserves_prefix_and_folds(tmp_path, monkeypatch):
    def sample(family, seed):
        return dict(family=family, geom_id=f"{family}_{seed}", sampler_source="freeass_teacher_live",
                    components=[seed], scale_m=1.)
    monkeypatch.setattr(surrogate, "sample_freeass_aircraft_spec", sample)
    path = tmp_path / "fold_plan.json"
    first = surrogate.freeze_production_plan(path, 1)
    full = surrogate.freeze_production_plan(path, 2)
    assert full == surrogate.production_plan(2)
    for fold, names in first["folds"].items():
        assert full["folds"][fold][:len(names)] == names
        assert {first["case_meta"][n]["fold"] for n in names} == {int(fold[-1])}
        geoms = {first["case_meta"][n]["geom_name"] for n in names}
        assert {first["geometry"][g]["family"] for g in geoms} == set(surrogate.ARCHETYPE_FAMILIES)
    for geom in full["geometry"]:
        rows = [r for r in full["case_meta"].values() if r["geom_name"] == geom]
        assert len({r["fold"] for r in rows}) == 1
        assert len({(r["alpha"], r["mach"]) for r in rows}) == len(rows) == 6
        assert sum(r["shape_gradient"] for r in rows) == 1
        assert sum(r["alpha"] == 4. for r in rows) == 2
    # Compute nodes must not need freeAss or silently substitute a different source.
    monkeypatch.setattr(surrogate, "sample_freeass_aircraft_spec",
                        lambda *args, **kw: dict(sampler_source="showcase_parametric_fallback"))
    assert surrogate.freeze_production_plan(path) == full
    with pytest.raises(RuntimeError, match="live freeAss"):
        surrogate.freeze_production_plan(path, 3)
    with pytest.raises(ValueError, match="shrink"):
        surrogate.freeze_production_plan(path, 1)
    damaged = json.loads(path.read_text())
    damaged["folds"]["fold_0"].pop()
    path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="damaged"):
        surrogate.freeze_production_plan(path)


def test_same_aircraft_has_one_mesh_cache_key(monkeypatch, tmp_path):
    monkeypatch.setattr(surrogate, "sample_freeass_aircraft_spec", lambda family, seed: dict(
        family=family, geom_id="g", sampler_source="unit", reference_area=1., reference_chord=1.,
        reference_point=[0., 0., 0.]))
    plan = surrogate.make_plan(["canard_layout"], 1, [-4, 4, 12], [.25, .5], [4], 42)
    monkeypatch.setattr(surrogate, "precompute_cases", lambda specs, *args, **kw: specs)
    specs = surrogate._produce_group(tmp_path, plan, 0, plan["folds"]["fold_0"], "cpu")
    assert len(specs) == 6 and len({s.mesh_loader for s in specs}) == 1


def test_all_failed_worker_reports_denominator_and_can_merge(tmp_path, monkeypatch):
    def incompatible(*args, **kwargs):
        raise ValueError("Incompatible mirror traces")

    monkeypatch.setattr(pre, "build_panel_mesh", incompatible)
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    faces = np.array([[0, 2, 1], [0, 3, 2], [1, 2, 3]])
    for rank in range(2):
        spec = pre.AeroCaseSpec("cocoanet", "fold_0", f"c{rank}", f"g{rank}", 0., .2, 1e6,
                               lambda: (xyz, faces))
        pre.precompute_cases([spec], tmp_path, f"fold_0_w{rank}", dataset_config={}, device="cpu")
    merged = pre.merge_worker_splits(tmp_path, "fold_0", 2)
    assert merged["total_available"] == len(merged["failures"]) == 2
    assert merged["completed"] == 0 and not merged["shards"]

    calls = 0

    def self_intersecting_skin():
        nonlocal calls
        calls += 1
        raise ValueError("Self-intersection in adapted half-wall")

    # Parallel prefetch must still attempt the geometry only once, while
    # recording every lost operating point.
    specs = [pre.AeroCaseSpec("probe", "invalid", f"case{i}", "g", float(i), .2, 1e6, self_intersecting_skin)
             for i in range(6)]
    rejected = pre.precompute_cases(specs, tmp_path, "invalid", dataset_config={}, device="cpu", prefetch_workers=4)
    assert calls == 1
    assert {row["case_name"] for row in rejected["failures"]} == {s.case_name for s in specs}


def test_double_delta_fold_hashes_only_selected_wall_but_preserves_geometry_source(tmp_path, monkeypatch):
    import json
    from tools.neural import external_adapters as ext

    row = dict(geom_name="g0", alpha_deg=11., mach=.3, reynolds=1e6,
               ref_area=2., ref_chord=1., ref_point=[0., 0., 0.],
               loads_rans=dict(CL=.5, CD=.05, CMy=-.02))
    manifest = tmp_path / "dpanel_ready" / "manifest.json"
    manifest.parent.mkdir()
    candidates = [dict(row, case_name="representative", surface_vtu="shape/first.vtu"),
                  dict(row, case_name="target", surface_vtu="11AOA2/wall.vtu"),
                  dict(row, case_name="target", surface_vtu="11AOA/wall.vtu")]
    manifest.write_text(json.dumps(dict(splits=dict(train=dict(records=candidates)))))

    hashed = []

    def file_hash(path):
        hashed.append(path.relative_to(tmp_path).as_posix())
        return "wall-signature"

    def mesh_source(cache, path, **settings):
        return path.relative_to(tmp_path).as_posix()

    monkeypatch.setattr(ext, "file_sha256", file_hash)
    monkeypatch.setattr(ext, "_load_or_extract_dd_mesh", mesh_source)
    (spec,), _ = ext.build_double_delta_specs(tmp_path, "train", mesh_cache_dir=tmp_path / "cache",
                                             case_filter={"dd_train_target"})
    assert [path for path in hashed if path.endswith(".vtu")] == ["extracted/11AOA/wall.vtu"]
    assert spec.mesh_loader() == "extracted/shape/first.vtu"
