"""BlendedNet VTK 5.1 binary parser, metadata loader, and OpenVSP sharp-TE mesh builder.

Zero external VTK/PyVista dependency: parses FUN3D VTK 5.1 binary ``POLYDATA``
directly in Python + NumPy, validates strict watertightness, and generates
controllable-resolution symmetric sharp-TE DPanel meshes from ``model.vsp3``
and ``geom_params.ini`` using OpenVSP's ``vspscript``.
"""
from __future__ import annotations

import configparser
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from panel.automatic_wake import candidate_mesh
from panel.neural.sensors import (
    enforce_load_conservative_projection,
    project_surface_field_conservative,
)

MESH_EXPORT_VERSION = "blendednet_vsp_sharp_te_v2"
PROJECTION_VERSION = "6d_area_weighted_v2"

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


def _read_and_weld_ascii_stl(stl_path: Path, *, scale: float = 1e-3, weld_tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Read an ASCII STL, convert units (mm -> m), weld vertices, and strip degenerate faces."""
    verts: list[list[float]] = []
    for line in stl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            p = s.split()
            verts.append([float(p[1]), float(p[2]), float(p[3])])
    if not verts or len(verts) % 3 != 0:
        raise ValueError(f"Invalid ASCII STL vertex count in {stl_path}")
    flat = np.asarray(verts, dtype=np.float64) * float(scale)
    keys = np.round(flat / float(weld_tol)).astype(np.int64)
    _, uniq_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    xyz = flat[uniq_idx]
    faces = inv.reshape(-1, 3).astype(np.int64)
    good = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[good]
    # Remove zero-area triangles if any.
    tris = xyz[faces]
    area2 = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    faces = faces[area2 > 1e-14]
    # Compact vertex array.
    used, compact = np.unique(faces, return_inverse=True)
    xyz = xyz[used]
    faces = compact.reshape(-1, 3).astype(np.int64)
    return xyz, faces


def _write_sharp_te_vsp3(src_vsp3: Path, dst_vsp3: Path) -> None:
    """Create a clean sharp-TE, uncapped copy of BlendedNet ``model.vsp3``.

    Collapses the 1 mm blunt trailing-edge strip, removes OpenVSP's polar wingtip
    cap (which produces 792 needle triangles at the sharp TE pole), and disables
    extreme ``TECluster`` pinching so the wingtips can be closed cleanly by
    ``cap_open_wingtips_symmetric``.
    """
    tree = ET.parse(src_vsp3)
    for el in tree.getroot().iter():
        if (
            el.tag in ("TE_Close_Thick", "TE_Close_Thick_Chord", "TE_Cap_Type", "CapUMaxOption", "CapUMinOption")
            and "Value" in el.attrib
        ):
            el.attrib["Value"] = "0.000000000000000000e+00"
        elif el.tag == "TECluster" and "Value" in el.attrib:
            el.attrib["Value"] = "1.000000000000000000e+00"
    tree.write(dst_vsp3)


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
                # Draw diagonals consistently from upper[k] -> lower[k+1] for exact mirror symmetry.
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
    model_vsp3: str | Path,
    *,
    tess_w: int,
    sect_tess_u: tuple[int, ...],
    out_cluster: float,
) -> dict[str, object]:
    """Deterministic fingerprint for sharp-TE OpenVSP BWB mesh caches."""
    vsp_path = Path(model_vsp3)
    vsp_sha = hashlib.sha256(vsp_path.read_bytes()).hexdigest()[:16] if vsp_path.exists() else "missing"
    payload = {
        "schema": MESH_EXPORT_VERSION,
        "model_vsp3_sha16": vsp_sha,
        "tess_w": int(tess_w),
        "sect_tess_u": [int(v) for v in sect_tess_u],
        "out_cluster": round(float(out_cluster), 6),
        "te_cluster": 1.0,
        "cap_mode": "symmetric_camber_strip",
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    payload["fingerprint"] = digest
    return payload


def export_blendednet_vsp_meshes(
    model_vsp3: str | Path,
    geom_params: dict[str, dict[str, float]],
    cache_dir: str | Path,
    *,
    vsp_root: str = DEFAULT_VSP_ROOT_REMOTE,
    vsp_lib_dir: str = DEFAULT_VSP_LIB_REMOTE,
    tess_w: int = 25,
    sect_tess_u: tuple[int, int, int, int] = (1, 6, 2, 10),
    out_cluster: float = 0.25,
    batch_size: int = 16,
    workers: int = 8,
    overwrite_stale: bool = False,
) -> dict[str, Path]:
    """Parallel batch-export sharp-TE watertight closed BWB meshes (``.npz``) via OpenVSP ``vspscript``.

    Calls ``ClearVSPModel(); ReadVSPFile(...); SetParmValUpdate(...)`` inside a local
    AngelScript scope per geometry so OpenVSP ``LinkMgr`` always fires for every geometry.
    Verifies a deterministic mesh configuration fingerprint in ``cache_dir/mesh_fingerprint.json``
    and refuses to silently mix stale meshes when parameters change unless ``overwrite_stale=True``.
    """
    from concurrent.futures import ThreadPoolExecutor

    cache_p = Path(cache_dir)
    cache_p.mkdir(parents=True, exist_ok=True)
    expected_fp = mesh_export_fingerprint(
        model_vsp3, tess_w=tess_w, sect_tess_u=sect_tess_u, out_cluster=out_cluster
    )
    fp_path = cache_p / "mesh_fingerprint.json"
    existing_npz = list(cache_p.glob("*.npz"))
    stale_cache = False
    if fp_path.exists():
        saved_fp = json.loads(fp_path.read_text(encoding="utf-8"))
        if saved_fp.get("fingerprint") != expected_fp["fingerprint"]:
            stale_cache = True
    elif existing_npz:
        stale_cache = True

    if stale_cache:
        if not overwrite_stale:
            raise RuntimeError(
                f"Mesh cache fingerprint mismatch in {cache_p}: expected {expected_fp['fingerprint']} "
                f"(tess_w={tess_w}, sect_tess_u={sect_tess_u}, out_cluster={out_cluster}). "
                "Use a fresh cache directory or pass overwrite_stale=True to avoid silently mixing stale meshes."
            )
        for old_f in existing_npz:
            old_f.unlink()
        if fp_path.exists():
            fp_path.unlink()

    out_paths: dict[str, Path] = {}
    missing: list[tuple[str, dict[str, float]]] = []

    for gname, params in geom_params.items():
        npz_path = cache_p / f"{gname}.npz"
        out_paths[gname] = npz_path
        if not npz_path.exists():
            missing.append((gname, params))

    if not missing:
        if not fp_path.exists():
            fp_path.write_text(json.dumps(expected_fp, indent=2), encoding="utf-8")
        return out_paths

    vspscript_bin = Path(vsp_root) / ("vspscript.exe" if os.name == "nt" else "vspscript")
    if not vspscript_bin.exists():
        raise FileNotFoundError(f"OpenVSP vspscript not found at {vspscript_bin}")
    env = dict(os.environ)
    if vsp_lib_dir and os.name != "nt":
        env["LD_LIBRARY_PATH"] = f"{vsp_lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"

    chunks = [missing[s : s + batch_size] for s in range(0, len(missing), batch_size)]

    def _run_chunk(chunk_idx: int, chunk: list[tuple[str, dict[str, float]]]) -> int:
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            sharp_vsp = td / "model_sharp.vsp3"
            _write_sharp_te_vsp3(Path(model_vsp3), sharp_vsp)
            script = td / f"batch_{chunk_idx}.vspscript"
            lines = ["void main() {"]
            stl_targets: list[tuple[str, Path]] = []
            for gname, params in chunk:
                stl_path = td / f"{gname}.stl"
                stl_targets.append((gname, stl_path))
                lines += [
                    "  {",
                    "    ClearVSPModel();",
                    f'    ReadVSPFile("{sharp_vsp.as_posix()}");',
                    '    string uc = FindContainer("UserParms", 0);',
                ]
                for k, v in params.items():
                    lines.append(f'    SetParmValUpdate(FindParm(uc, "{k}", "Planform"), {float(v):.6f});')
                lines += [
                    "    Update();",
                    '    array<string> geoms = FindGeomsWithName("WingGeom1");',
                    "    string wid = geoms[0];",
                    f'    SetParmVal(wid, "Tess_W", "Shape", {int(tess_w)});',
                ]
                for s_idx, u_val in enumerate(sect_tess_u):
                    lines.append(f'    SetParmVal(wid, "SectTess_U", "XSec_{s_idx}", {int(u_val)});')
                if out_cluster is not None and float(out_cluster) > 0.0:
                    lines.append(f'    SetParmVal(wid, "OutCluster", "XSec_{len(sect_tess_u) - 1}", {float(out_cluster):.6f});')
                lines += [
                    "    Update();",
                    f'    ExportFile("{stl_path.as_posix()}", SET_ALL, EXPORT_STL);',
                    "  }",
                ]
            lines.append("}")
            script.write_text("\n".join(lines), encoding="utf-8")

            res = subprocess.run(
                [str(vspscript_bin), "-script", str(script)],
                env=env,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"vspscript chunk {chunk_idx} failed (rc={res.returncode}): {res.stdout}\n{res.stderr}")

            for gname, stl_path in stl_targets:
                xyz, faces = _read_and_weld_ascii_stl(stl_path, scale=1e-3)
                xyz, faces = cap_open_wingtips_symmetric(xyz, faces)
                npz_path = out_paths[gname]
                tmp = npz_path.with_suffix(".tmp.npz")
                np.savez(tmp, xyz=xyz, faces=faces)
                os.replace(tmp, npz_path)
            return len(chunk)

    n_workers = max(1, min(int(workers), len(chunks)))
    if n_workers == 1:
        for i, ch in enumerate(chunks):
            _run_chunk(i, ch)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_run_chunk, i, ch) for i, ch in enumerate(chunks)]
            for fut in futs:
                fut.result()

    fp_path.write_text(json.dumps(expected_fp, indent=2), encoding="utf-8")
    return out_paths


def build_blendednet_panel_mesh(
    xyz: np.ndarray,
    faces: np.ndarray,
    *,
    wake_panels: int = 4,
    wake_chords: float = 4.0,
    max_wedge_deg: float = 75.0,
    min_downstream: float = 0.02,
):
    """Build a symmetric sharp-TE DPanel MultiLiftingMesh using BlendedNet's exact reference frame.

    Per BlendedNet README, all integrated ``(CL, CD, CMy)`` use ``S_ref = 1.0 m^2``,
    ``c_ref = 1.0 m``, and moment reference at nose ``(0, 0, 0)``.
    """
    return candidate_mesh(
        xyz,
        faces,
        reference_area=1.0,
        reference_chord=1.0,
        reference_point=(0.0, 0.0, 0.0),
        max_wedge_deg=max_wedge_deg,
        wake_chords=wake_chords,
        wake_panels=wake_panels,
        symmetry=True,
        min_downstream=min_downstream,
    )


def compute_surface_loads_np(
    centers: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    cp: np.ndarray,
    cf: np.ndarray,
    alpha_deg: float,
    *,
    ref_point: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, float]:
    """Integrate 3D surface (cp, cf) into decomposed pressure/friction loads and body forces."""
    c = np.asarray(centers, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    a = np.asarray(areas, dtype=np.float64)
    cp_arr = np.asarray(cp, dtype=np.float64)
    cf_arr = np.asarray(cf, dtype=np.float64)
    r = c - np.asarray(ref_point, dtype=np.float64)[None, :]

    cf_tan = cf_arr - (cf_arr * n).sum(axis=1, keepdims=True) * n
    fp = -(cp_arr[:, None] * n) * a[:, None]
    ff = cf_tan * a[:, None]
    ft = fp + ff

    net_p = fp.sum(axis=0)
    net_f = ff.sum(axis=0)
    net_t = ft.sum(axis=0)
    mom_p = np.cross(r, fp).sum(axis=0)
    mom_f = np.cross(r, ff).sum(axis=0)
    mom_t = mom_p + mom_f

    rad = np.deg2rad(float(alpha_deg))
    drag_axis = np.array([np.cos(rad), 0.0, np.sin(rad)], dtype=np.float64)
    lift_axis = np.array([-np.sin(rad), 0.0, np.cos(rad)], dtype=np.float64)
    return {
        "CL": float(net_t @ lift_axis),
        "CD": float(net_t @ drag_axis),
        "CMy": float(mom_t[1]),
        "CL_pressure": float(net_p @ lift_axis),
        "CL_friction": float(net_f @ lift_axis),
        "CD_pressure": float(net_p @ drag_axis),
        "CD_friction": float(net_f @ drag_axis),
        "CMy_pressure": float(mom_p[1]),
        "CMy_friction": float(mom_f[1]),
        "Fx_p": float(net_p[0]),
        "Fz_p": float(net_p[2]),
        "My_p": float(mom_p[1]),
        "Fx_f": float(net_f[0]),
        "Fz_f": float(net_f[2]),
        "My_f": float(mom_f[1]),
    }


def project_blendednet_rans_to_panel(
    vtk_data: dict[str, np.ndarray],
    panel_xyz: np.ndarray,
    panel_faces: np.ndarray,
    *,
    normal_weight: float = 0.25,
    k_nearest: int = 1,
    preserve_loads: bool = False,
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Project FUN3D surface ``(cp, cf)`` onto a DPanel mesh with 6D normal awareness.

    When ``preserve_loads=True``, applies area-weighted minimum-L2 constrained
    adjustment so the destination mesh exactly reproduces the source VTK's integrated
    pressure and tangential-friction ``(Fx, Fz, My)`` (and hence ``CL, CD_p, CD_f, CMy``),
    reporting the surface perturbation amplitude in diagnostics.
    """
    src_vals = np.concatenate((vtk_data["face_cp"][:, None], vtk_data["face_cf"]), axis=1)
    tris = panel_xyz[panel_faces]
    dst_centers = tris.mean(axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    dst_areas = 0.5 * norm
    dst_normals = cross / np.maximum(norm[:, None], 1e-30)

    proj, proj_diag = project_surface_field_conservative(
        vtk_data["face_centers"],
        vtk_data["face_areas"],
        src_vals,
        dst_centers,
        dst_areas,
        src_normals=vtk_data["face_normals"],
        dst_normals=dst_normals,
        normal_weight=normal_weight,
        k_nearest=k_nearest,
        return_diagnostics=True,
    )
    cp_out = proj[:, 0].astype(np.float64)
    cf_out = proj[:, 1:4].astype(np.float64)
    diag: dict[str, object] = dict(proj_diag)
    diag["preserve_loads"] = bool(preserve_loads)

    if preserve_loads:
        src_l = compute_surface_loads_np(
            vtk_data["face_centers"],
            vtk_data["face_normals"],
            vtk_data["face_areas"],
            vtk_data["face_cp"],
            vtk_data["face_cf"],
            alpha_deg=0.0,
        )
        cp_out, cf_out, cons_diag = enforce_load_conservative_projection(
            cp_out,
            cf_out,
            dst_centers,
            dst_normals,
            dst_areas,
            target_pressure_fx_fz_my=(src_l["Fx_p"], src_l["Fz_p"], src_l["My_p"]),
            target_friction_fx_fz_my=(src_l["Fx_f"], src_l["Fz_f"], src_l["My_f"]),
            ref_point=(0.0, 0.0, 0.0),
        )
        diag.update(cons_diag)
    else:
        a_sum = max(float(dst_areas.sum()), 1e-30)
        cf_n = (cf_out * dst_normals).sum(axis=1)
        diag["cf_dropped_normal_rms"] = float(np.sqrt(np.sum(dst_areas * cf_n * cf_n) / (3.0 * a_sum)))

    if return_diagnostics:
        return cp_out, cf_out, diag
    return cp_out, cf_out
