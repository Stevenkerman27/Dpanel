"""BlendedNet VTK 5.1 binary parser, metadata loader, and native ``loft_mesh`` builder.

Zero external VTK/PyVista/OpenVSP dependency: parses FUN3D VTK 5.1 binary ``POLYDATA``
directly in Python + NumPy, slices each watertight ``+y`` BWB surface directly into
DPanel's native variable-chord structured ``panel.loft_mesh`` topology, and preserves
strict fail-closed cache fingerprinting.
"""
from __future__ import annotations

import configparser
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np

from panel.universal_mesher import Geometry3D, mesh_geometry_universal, surface_geometry_key
from panel.neural import (
    build_panel_mesh,
    compact_surface_mesh,
    compute_surface_loads_np,
    load_rans_mesh_smoothing_config,
    project_surface_rans_to_panel,
)

_DEFAULT_SMOOTHING = load_rans_mesh_smoothing_config()
MESH_EXPORT_VERSION = _DEFAULT_SMOOTHING.surface_meshing.mesher_version
PROJECTION_VERSION = _DEFAULT_SMOOTHING.projection.projection_version

# Retained solely for CLI backward compatibility with historical callers.
DEFAULT_VSP_ROOT_REMOTE = "/mnt/sda/zyx/Grass/.runtime/openvsp/opt/OpenVSP"
DEFAULT_VSP_LIB_REMOTE = "/mnt/sda/zyx/Grass/.runtime/openvsp/usr/lib/x86_64-linux-gnu"


@dataclass
class BlendedNetCase:
    split: str
    case_name: str
    geom_name: str
    alt_kft: float
    reynolds: float
    mach: float
    alpha_deg: float
    beta_deg: float
    cd: float
    cl: float
    cmy: float
    vtk_path: Path


def read_blendednet_vtk(path: str | Path) -> dict[str, np.ndarray]:
    """Parse a BlendedNet FUN3D VTK 5.1 binary POLYDATA file using pure Python + NumPy.

    Returns dict with ``points [V, 3]``, ``faces [F, 3]``, ``cp [V]``, ``cf [V, 3]``,
    ``face_centers [F, 3]``, ``face_areas [F]``, ``face_normals [F, 3]``,
    ``face_cp [F]``, and ``face_cf [F, 3]``.
    """
    data = Path(path).read_bytes()
    idx = 0
    n_bytes = len(data)

    def readline() -> str:
        nonlocal idx
        nl = data.index(b"\n", idx)
        line = data[idx:nl].decode("ascii", errors="replace").strip()
        idx = nl + 1
        return line

    pts: np.ndarray | None = None
    faces: np.ndarray | None = None
    point_data: dict[str, np.ndarray] = {}
    in_pd = False
    n_poly = n_conn = n_pd = 0

    while idx < n_bytes:
        line = readline()
        if not line:
            continue
        toks = line.split()
        kw = toks[0]
        if kw == "POINTS":
            n = int(toks[1])
            dt = ">f8" if toks[2] == "double" else ">f4"
            pts = np.frombuffer(data, dtype=dt, count=n * 3, offset=idx).reshape(n, 3).astype(np.float64)
            idx += n * 3 * np.dtype(dt).itemsize
        elif kw == "POLYGONS":
            n_poly, n_ints = int(toks[1]), int(toks[2])
            if data[idx : idx + 7] == b"OFFSETS":
                n_conn = n_ints
                continue
            raw = np.frombuffer(data, dtype=">i4", count=n_ints, offset=idx).reshape(n_poly, 4)
            faces = raw[:, 1:].astype(np.int64)
            idx += n_ints * 4
        elif kw == "OFFSETS":
            dt = ">i8" if "64" in toks[1] else ">i4"
            idx += n_poly * np.dtype(dt).itemsize
        elif kw == "CONNECTIVITY":
            dt = ">i8" if "64" in toks[1] else ">i4"
            faces = np.frombuffer(data, dtype=dt, count=n_conn, offset=idx).reshape(-1, 3).astype(np.int64)
            idx += n_conn * np.dtype(dt).itemsize
        elif kw == "POINT_DATA":
            in_pd = True
            n_pd = int(toks[1])
        elif kw == "SCALARS" and in_pd:
            name, tname = toks[1], toks[2]
            _ = readline()  # LOOKUP_TABLE default
            dt = ">f8" if tname == "double" else ">f4"
            point_data[name] = np.frombuffer(data, dtype=dt, count=n_pd, offset=idx).astype(np.float64)
            idx += n_pd * np.dtype(dt).itemsize
        elif kw == "FIELD" and in_pd:
            for _ in range(int(toks[2])):
                ah = readline()
                while not ah:
                    ah = readline()
                at = ah.split()
                aname, ncomp, ntup, tname = at[0], int(at[1]), int(at[2]), at[3]
                dt = ">f8" if tname == "double" else ">f4"
                arr = np.frombuffer(data, dtype=dt, count=ncomp * ntup, offset=idx).astype(np.float64)
                if ncomp > 1:
                    arr = arr.reshape(ntup, ncomp)
                point_data[aname] = arr
                idx += ncomp * ntup * np.dtype(dt).itemsize

    if pts is None or faces is None:
        raise ValueError(f"Failed to parse POINTS/POLYGONS from {path}")
    for key in ("cp", "cf_x", "cf_y", "cf_z"):
        if key not in point_data:
            raise ValueError(f"Missing point field {key!r} in {path}")

    cp_v = point_data["cp"]
    cf_v = np.stack((point_data["cf_x"], point_data["cf_y"], point_data["cf_z"]), axis=1)

    tris = pts[faces]
    face_centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    face_areas = 0.5 * norm
    face_normals = cross / np.maximum(norm[:, None], 1e-30)

    face_cp = cp_v[faces].mean(axis=1)
    face_cf = cf_v[faces].mean(axis=1)
    return {
        "points": pts,
        "faces": faces,
        "cp": cp_v,
        "cf": cf_v,
        "face_centers": face_centers,
        "face_areas": face_areas,
        "face_normals": face_normals,
        "face_cp": face_cp,
        "face_cf": face_cf,
    }


def load_blendednet_geom_params(root: str | Path, split: str) -> dict[str, dict[str, float]]:
    """Read ``<root>/<split>/geom_params.ini`` -> ``{geom_name: {param: val_mm}}``."""
    ini_path = Path(root) / split / "geom_params.ini"
    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read(ini_path, encoding="utf-8")
    out: dict[str, dict[str, float]] = {}
    for sec in parser.sections():
        out[sec] = {k: float(v) for k, v in parser[sec].items()}
    return out


def load_blendednet_cases(root: str | Path, split: str, *, only_existing_vtk: bool = True) -> list[BlendedNetCase]:
    """Read ``<root>/<split>/case_data.dat`` (authoritative table, ignores orphan VTKs)."""
    root_p = Path(root)
    dat_path = root_p / split / "case_data.dat"
    vtk_dir = root_p / split / "vtk"
    cases: list[BlendedNetCase] = []
    for line in dat_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        case_name, geom_name = parts[0], parts[1]
        vtk_path = vtk_dir / f"{case_name}.vtk"
        if only_existing_vtk and not vtk_path.exists():
            continue
        cases.append(
            BlendedNetCase(
                split=split,
                case_name=case_name,
                geom_name=geom_name,
                alt_kft=float(parts[2]),
                reynolds=float(parts[3]),
                mach=float(parts[4]),
                alpha_deg=float(parts[5]),
                beta_deg=float(parts[6]),
                cd=float(parts[7]),
                cl=float(parts[8]),
                cmy=float(parts[9]),
                vtk_path=vtk_path,
            )
        )
    return cases


def cap_open_wingtips_symmetric(xyz: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Close open wingtip airfoil boundary loops with mirror-symmetric camber-strip triangles."""
    edge_count: dict[tuple[int, int], int] = {}
    dir_edges: list[tuple[int, int, tuple[int, int]]] = []
    for a, b, c in faces:
        a_i, b_i, c_i = int(a), int(b), int(c)
        for u, v in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
            key = (u, v) if u < v else (v, u)
            edge_count[key] = edge_count.get(key, 0) + 1
            dir_edges.append((u, v, key))
    nxt = {v: u for u, v, key in dir_edges if edge_count[key] == 1}
    if not nxt:
        return xyz, faces

    visited: set[int] = set()
    new_faces: list[list[int]] = []
    extra_pts: list[np.ndarray] = []
    n_base = len(xyz)

    for start in list(nxt.keys()):
        if start in visited:
            continue
        loop: list[int] = []
        cur = start
        while cur not in visited:
            visited.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        pts = xyz[loop]
        le_i = int(np.argmin(pts[:, 0]))
        loop = loop[le_i:] + loop[:le_i]
        te_i = int(np.argmax(xyz[loop, 0]))
        side_a = loop[: te_i + 1]
        side_b = [loop[0]] + loop[te_i:][::-1]
        if len(side_a) == len(side_b) and len(side_a) >= 3:
            n = len(side_a)
            a_is_upper = float(xyz[side_a[1:-1], 2].mean()) >= float(xyz[side_b[1:-1], 2].mean())
            new_faces.append([side_a[0], side_a[1], side_b[1]])
            for k in range(1, n - 2):
                a0, a1, b0, b1 = side_a[k], side_a[k + 1], side_b[k], side_b[k + 1]
                if a_is_upper:
                    new_faces.append([a0, a1, b1])
                    new_faces.append([a0, b1, b0])
                else:
                    new_faces.append([a0, a1, b0])
                    new_faces.append([a1, b1, b0])
            new_faces.append([side_a[n - 2], side_a[n - 1], side_b[n - 2]])
        else:
            c_idx = n_base + len(extra_pts)
            extra_pts.append(pts.mean(axis=0))
            m = len(loop)
            for k in range(m):
                new_faces.append([loop[k], loop[(k + 1) % m], c_idx])

    out_xyz = np.vstack([xyz, np.asarray(extra_pts, dtype=np.float64)]) if extra_pts else xyz
    out_faces = np.vstack([faces, np.asarray(new_faces, dtype=np.int64)])
    return out_xyz, out_faces


def mesh_export_fingerprint(
    model_vsp3: str | Path | None = None,
    *,
    target_faces: int | None = None,
    chord: int | None = None,
    span: int | None = None,
    min_half_thickness_ratio: float | None = None,
    meshing_method: str | None = None,
    **legacy_overrides: object,
) -> dict[str, object]:
    """Deterministic fingerprint for BlendedNet BWB mesh caches (pure-geometry Gmsh 5 v7)."""
    sm = load_rans_mesh_smoothing_config().surface_meshing
    if target_faces is not None:
        eff_tf = int(target_faces)
    elif chord is not None or span is not None:
        eff_tf = max(120, 4 * int(chord or 18) * int(span or 18))
    else:
        eff_tf = int(sm.base_target_faces)
    eff_mht = sm.min_half_thickness_ratio if min_half_thickness_ratio is None else float(min_half_thickness_ratio)
    eff_method = sm.engine if meshing_method is None else str(meshing_method)
    payload: dict[str, object] = {
        "schema": sm.mesher_version,
        "meshing_fp": load_rans_mesh_smoothing_config().meshing_fingerprint(),
        "engine": eff_method,
        "target_faces": eff_tf,
        "min_panels_per_chord": int(sm.min_panels_per_chord),
        "span_anisotropy_max": round(float(sm.span_anisotropy_max), 6),
        "tip_refine_factor": round(float(sm.tip_refine_factor), 6),
        "collar_le_rows": int(sm.collar_le_rows),
        "collar_te_rows": int(sm.collar_te_rows),
        "collar_depth_h_ratio": round(float(sm.collar_depth_h_ratio), 6),
        "collar_max_chord_frac": round(float(sm.collar_max_chord_frac), 6),
        "sharp_tip_min_chord_ratio": round(float(sm.sharp_tip_min_chord_ratio), 6),
        "min_half_thickness_ratio": round(eff_mht, 8),
        "grow_ratio": round(float(sm.grow_ratio), 6),
    }
    if model_vsp3 is not None:
        vsp_path = Path(model_vsp3)
        if vsp_path.exists():
            payload["model_vsp3_sha16"] = hashlib.sha256(vsp_path.read_bytes()).hexdigest()[:16]
    # Include any non-None legacy override (e.g. out_cluster=0.25) so stale-cache tests fail closed.
    for key in sorted(legacy_overrides):
        val = legacy_overrides[key]
        if val is not None:
            payload[f"legacy_{key}"] = list(val) if isinstance(val, tuple) else val
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    payload["fingerprint"] = digest
    return payload


def _geom_param_sha16(params: dict[str, float]) -> str:
    canonical = {str(k): round(float(v), 8) for k, v in sorted(params.items())}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _check_panel_mesh_ok(x_chk: np.ndarray, f_chk: np.ndarray) -> bool:
    try:
        xc, fc, _ = compact_surface_mesh(x_chk, f_chk)
        build_panel_mesh(xc, fc, ref_area=1.0, ref_chord=1.0, ref_point=(0.0, 0.0, 0.0), symmetry=True)
        return True
    except Exception:
        return False


def _save_bwb_npz_atomic(npz_path: Path, xyz: np.ndarray, faces: np.ndarray, sha16: str, mode_tag: str,
                         *, mesh_fp: str, source_key: str, components: np.ndarray) -> None:
    tmp = npz_path.with_name(f"{npz_path.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.npz")
    np.savez(
        tmp,
        xyz=xyz,
        faces=faces,
        geom_param_sha16=np.array(sha16), mesh_fp=mesh_fp, source_key=source_key,
        face_component_id=components,
        export_mode=np.array(mode_tag),
    )
    os.replace(tmp, npz_path)


def _export_one_blendednet_loft(task: dict[str, object]) -> tuple[str, str]:
    gname = str(task["geom_name"])
    vtk_path = Path(str(task["vtk_path"]))
    out_path = Path(str(task["out_path"]))
    sha16 = str(task["sha16"])
    surf = read_blendednet_vtk(vtk_path)
    xyz, faces, meta = mesh_geometry_universal(
        Geometry3D.from_surface(surf["points"], surf["faces"]), return_meta=True,
        target_faces=int(task["target_faces"]),
        min_half_thickness_ratio=float(task["min_half_thickness_ratio"]),
    )
    sm = load_rans_mesh_smoothing_config().surface_meshing
    mode_tag = sm.mesher_version if _check_panel_mesh_ok(xyz, faces) else f"{sm.mesher_version}_unverified"
    _save_bwb_npz_atomic(out_path, xyz, faces, sha16, mode_tag, mesh_fp=str(task["mesh_fp"]),
                         source_key=surface_geometry_key(surf["points"], surf["faces"]),
                         components=meta["face_component_id"])
    return gname, mode_tag


def export_blendednet_loft_meshes(
    geom_params: dict[str, dict[str, float]],
    cache_dir: str | Path,
    *,
    vtk_paths: dict[str, Path] | None = None,
    data_root: str | Path | None = None,
    split: str | None = None,
    model_vsp3: str | Path | None = None,
    target_faces: int | None = None,
    chord: int | None = None,
    span: int | None = None,
    min_half_thickness_ratio: float | None = None,
    workers: int = 12,
    overwrite_stale: bool = False,
    **legacy_overrides: object,
) -> dict[str, Path]:
    """Parallel-build pure-geometry Gmsh 5 BWB caches (``.npz``) directly from BlendedNet VTK surfaces."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    sm = load_rans_mesh_smoothing_config().surface_meshing
    if target_faces is not None:
        eff_tf = int(target_faces)
    elif chord is not None or span is not None:
        eff_tf = max(120, 4 * int(chord or 18) * int(span or 18))
    else:
        eff_tf = int(sm.base_target_faces)
    eff_mht = sm.min_half_thickness_ratio if min_half_thickness_ratio is None else float(min_half_thickness_ratio)

    cache_p = Path(cache_dir)
    cache_p.mkdir(parents=True, exist_ok=True)
    expected_fp = mesh_export_fingerprint(
        model_vsp3,
        target_faces=eff_tf,
        min_half_thickness_ratio=eff_mht,
        **legacy_overrides,
    )
    fp_path = cache_p / "mesh_fingerprint.json"
    existing_npz = list(cache_p.glob("*.npz"))
    stale_cache = False
    saved_geom_hashes: dict[str, str] = {}
    if fp_path.exists():
        saved_fp = json.loads(fp_path.read_text(encoding="utf-8"))
        if saved_fp.get("fingerprint") != expected_fp["fingerprint"]:
            stale_cache = True
        else:
            saved_geom_hashes = dict(saved_fp.get("geom_param_hashes", {}))
    elif existing_npz:
        stale_cache = True

    if stale_cache:
        if not overwrite_stale:
            raise RuntimeError(
                f"Mesh cache fingerprint mismatch in {cache_p}: expected {expected_fp['fingerprint']} "
                f"(engine={sm.engine}, target_faces={eff_tf}). "
                "Use a fresh cache directory or pass overwrite_stale=True to avoid silently mixing stale meshes."
            )
        for old_f in existing_npz:
            old_f.unlink()
        if fp_path.exists():
            fp_path.unlink()
        saved_geom_hashes = {}

    out_paths: dict[str, Path] = {}
    missing: list[str] = []
    req_hashes = {gname: _geom_param_sha16(params) for gname, params in geom_params.items()}

    for gname in geom_params:
        npz_path = cache_p / f"{gname}.npz"
        out_paths[gname] = npz_path
        cur_h = req_hashes[gname]
        if not npz_path.exists():
            missing.append(gname)
        else:
            saved_h = saved_geom_hashes.get(gname)
            if saved_h != cur_h:
                if not overwrite_stale:
                    raise RuntimeError(
                        f"Mesh cache geom_params hash mismatch for {gname!r} in {cache_p}: "
                        f"saved={saved_h!r} vs expected={cur_h!r}. "
                        "Use a fresh cache directory or pass overwrite_stale=True."
                    )
                npz_path.unlink()
                missing.append(gname)

    def _write_fp_atomic() -> None:
        merged = dict(saved_geom_hashes)
        merged.update(req_hashes)
        payload = dict(expected_fp)
        payload["geom_param_hashes"] = merged
        tmp_fp = fp_path.with_name(f"{fp_path.stem}.json.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        tmp_fp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_fp, fp_path)

    # Resolve one reference VTK per geometry only AFTER cache fingerprint validation passes.
    ref_vtks: dict[str, Path] = {str(k): Path(v) for k, v in (vtk_paths or {}).items()}
    if any(g not in ref_vtks for g in geom_params):
        if data_root is not None:
            eff_split = split or cache_p.name
            for c in load_blendednet_cases(data_root, eff_split, only_existing_vtk=True):
                ref_vtks.setdefault(c.geom_name, c.vtk_path)
    unresolved = [g for g in geom_params if g not in ref_vtks or not ref_vtks[g].is_file()]
    if unresolved:
        raise FileNotFoundError(
            f"Missing reference VTK surface(s) for BlendedNet native loft slicing: {unresolved[:5]} "
            f"(count={len(unresolved)})"
        )

    for g, path in out_paths.items():
        if not path.exists():
            continue
        surf = read_blendednet_vtk(ref_vtks[g])
        key = surface_geometry_key(surf["points"], surf["faces"])
        with np.load(path, allow_pickle=False) as cached:
            if (str(cached.get("mesh_fp", "")) != expected_fp["fingerprint"]
                    or str(cached.get("source_key", "")) != key or "face_component_id" not in cached):
                missing.append(g)
    if not missing:
        return out_paths

    tasks = [
        {
            "geom_name": gname,
            "vtk_path": str(ref_vtks[gname]),
            "out_path": str(out_paths[gname]),
            "sha16": req_hashes[gname],
            "mesh_fp": expected_fp["fingerprint"],
            "meshing_method": sm.engine,
            "target_faces": eff_tf,
            "min_half_thickness_ratio": eff_mht,
        }
        for gname in missing
    ]

    n_workers = max(1, min(int(workers), len(tasks)))
    done_n = 0
    total_n = len(tasks)
    if n_workers == 1:
        for t in tasks:
            _export_one_blendednet_loft(t)
            done_n += 1
            if done_n % 64 == 0 or done_n == total_n:
                print(f"[export_bwb_loft] {done_n}/{total_n} sliced", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_export_one_blendednet_loft, t) for t in tasks]
            for fut in as_completed(futs):
                fut.result()
                done_n += 1
                if done_n % 64 == 0 or done_n == total_n:
                    print(f"[export_bwb_loft] {done_n}/{total_n} sliced", flush=True)

    _write_fp_atomic()
    return out_paths


def export_blendednet_vsp_meshes(
    model_vsp3: str | Path,
    geom_params: dict[str, dict[str, float]],
    cache_dir: str | Path,
    *,
    vtk_paths: dict[str, Path] | None = None,
    data_root: str | Path | None = None,
    split: str | None = None,
    vsp_root: str = DEFAULT_VSP_ROOT_REMOTE,
    vsp_lib_dir: str = DEFAULT_VSP_LIB_REMOTE,
    tess_w: int | None = None,
    sect_tess_u: tuple[int, int, int, int] | None = None,
    out_cluster: float | None = None,
    le_cluster: float | None = None,
    adaptive_sect_tess_u: bool | None = None,
    target_total_u: int | None = None,
    post_flip_relax: bool | None = None,
    batch_size: int = 8,
    workers: int = 12,
    overwrite_stale: bool = False,
) -> dict[str, Path]:
    """Compatibility alias forwarding to native ``export_blendednet_loft_meshes`` (zero OpenVSP calls)."""
    del vsp_root, vsp_lib_dir, batch_size
    eff_root = Path(model_vsp3).parent if data_root is None else Path(data_root)
    return export_blendednet_loft_meshes(
        geom_params,
        cache_dir,
        vtk_paths=vtk_paths,
        data_root=eff_root,
        split=split,
        model_vsp3=model_vsp3,
        workers=workers,
        overwrite_stale=overwrite_stale,
        tess_w=tess_w,
        sect_tess_u=sect_tess_u,
        out_cluster=out_cluster,
        le_cluster=le_cluster,
        adaptive_sect_tess_u=adaptive_sect_tess_u,
        target_total_u=target_total_u,
        post_flip_relax=post_flip_relax,
    )


def build_blendednet_panel_mesh(
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    wake_panels: int | None = None,
    wake_chords: float | None = None,
    max_wedge_deg: float | None = None,
    min_downstream: float | None = None,
):
    """Thin alias delegating to dataset-agnostic ``panel.neural.build_panel_mesh``.

    Per BlendedNet README, integrated ``(CL, CD, CMy)`` use ``S_ref = 1.0 m^2``,
    ``c_ref = 1.0 m``, and moment reference at nose ``(0, 0, 0)``.
    """
    return build_panel_mesh(
        xyz,
        faces,
        ref_area=1.0,
        ref_chord=1.0,
        ref_point=(0.0, 0.0, 0.0),
        symmetry=True,
        wake_panels=wake_panels,
        wake_chords=wake_chords,
        max_wedge_deg=max_wedge_deg,
        min_downstream=min_downstream,
    )


def project_blendednet_rans_to_panel(
    vtk_data: dict[str, np.ndarray],
    panel_xyz: np.ndarray,
    panel_faces: np.ndarray,
    *,
    normal_weight: float | None = None,
    k_nearest: int | None = None,
    preserve_loads: bool | None = None,
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Thin alias delegating to dataset-agnostic ``panel.neural.project_surface_rans_to_panel``."""
    return project_surface_rans_to_panel(
        vtk_data["face_centers"],
        vtk_data["face_normals"],
        vtk_data["face_areas"],
        vtk_data["face_cp"],
        vtk_data["face_cf"],
        panel_xyz,
        panel_faces,
        src_points=vtk_data.get("points"),
        src_faces=vtk_data.get("faces"),
        src_point_cp=vtk_data.get("cp"),
        src_point_cf=vtk_data.get("cf"),
        ref_point=(0.0, 0.0, 0.0),
        normal_weight=normal_weight,
        k_nearest=k_nearest,
        preserve_loads=preserve_loads,
        return_diagnostics=return_diagnostics,
    )
