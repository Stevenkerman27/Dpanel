"""OpenVSP/VSPAERO-style momentum actuator disk model (pure PyTorch FP64).

Couples rotational propeller slipstreams (axial acceleration, mass-conserving
streamtube contraction, angular-momentum-conserving swirl, and Bernoulli total
pressure jump) into DPanel's Dirichlet P1 Galerkin solver via exact velocity
decomposition:

    u = U_inf + v_disk + grad(phi),   mu = Phi_inf + phi

Wall impermeability modifies only the right-hand side via the exact analytic
triangle single-layer source potential:

    A mu + W Gamma = b_inf - S_weak(v_disk . n)

so the wall/wake operators A, W, M, J remain invariant across thrust, RPM, and
two-way wing-to-disk inflow iterations.  No NumPy or SciPy imports (Route B).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping, Sequence

import torch

DTYPE = torch.float64

_GL_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_DUFFY_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_DISK_QUAD_CACHE: dict[tuple[int, int, float, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _gauss_legendre_unit(order: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Legendre nodes and weights on [0, 1] using Golub-Welsch in Torch."""
    dev_key = str(torch.device(device))
    key = (int(order), dev_key)
    cached = _GL_CACHE.get(key)
    if cached is not None:
        return cached
    k = torch.arange(1, order, dtype=DTYPE, device="cpu")
    off = k / torch.sqrt(4.0 * k * k - 1.0)
    jac = torch.diag(off, 1) + torch.diag(off, -1)
    nodes, vecs = torch.linalg.eigh(jac)
    x = 0.5 * (nodes + 1.0)
    w = vecs[0].square()
    out = (x.to(device=device), w.to(device=device))
    _GL_CACHE[key] = out
    return out


def duffy_rule_torch(order: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-Torch Duffy triangle quadrature matching panel.p1_galerkin_wall._duffy_rule."""
    dev_key = str(torch.device(device))
    key = (int(order), dev_key)
    cached = _DUFFY_CACHE.get(key)
    if cached is not None:
        return cached
    q, w = _gauss_legendre_unit(order, device)
    u, v = torch.meshgrid(q, q, indexing="ij")
    wu, wv = torch.meshgrid(w, w, indexing="ij")
    weights = (wu * wv * (1.0 - u)).reshape(-1)
    bary = torch.stack(((1.0 - u) * (1.0 - v), u, (1.0 - u) * v), dim=-1).reshape(-1, 3)
    out = (bary, weights)
    _DUFFY_CACHE[key] = out
    return out


def _sigmoid_tanh(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.tanh(z))


def _normalize_vec3(vec: Sequence[float], name: str) -> tuple[float, float, float]:
    vals = tuple(float(v) for v in vec)
    if len(vals) != 3 or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be a finite 3-vector")
    return vals


def _normalize_curve(curve, name: str):
    if curve is None:
        return None
    pts = tuple((float(j), float(v)) for j, v in curve)
    if len(pts) < 2:
        raise ValueError(f"{name} must have at least 2 (J, value) points")
    pts = tuple(sorted(pts, key=lambda item: item[0]))
    for (j0, v0), (j1, v1) in zip(pts[:-1], pts[1:]):
        if not (math.isfinite(j0) and math.isfinite(v0) and math.isfinite(j1) and math.isfinite(v1)):
            raise ValueError(f"{name} contains non-finite entries")
        if j1 <= j0:
            raise ValueError(f"{name} must have strictly increasing J values")
    return pts


@dataclass(frozen=True)
class ActuatorDisk:
    """Momentum actuator disk specification (dimensionless or OpenVSP style).

    ``axis`` points in the downstream slipstream direction (default ``(1, 0, 0)``),
    so positive thrust accelerates air along ``+axis`` and pushes the aircraft
    along ``-axis``.

    Supply either propeller coefficients ``(CT, CP, J)`` (or ``rpm`` + ``vinf``
    to derive ``J``) or direct disk loading coefficients ``(Tc, Qc)``.
    """

    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    diameter: float = 1.0
    hub_diameter: float = 0.0
    CT: float | None = None
    CP: float | None = None
    J: float | None = None
    rpm: float | None = None
    vinf: float | None = None
    Tc: float | None = None
    Qc: float | None = None
    spin: int = 1
    mirror_spin: str = "counter"
    swirl: bool = True
    loading: str = "conway_elliptic"
    edge_smoothing: float = 0.03
    coupling: str = "two_way"
    ct_curve: tuple[tuple[float, float], ...] | None = None
    cp_curve: tuple[tuple[float, float], ...] | None = None
    dCT_dJ: float | None = None
    dCP_dJ: float | None = None
    name: str = "prop_0"

    def __post_init__(self):
        center = _normalize_vec3(self.center, "center")
        axis_raw = _normalize_vec3(self.axis, "axis")
        anorm = math.sqrt(sum(v * v for v in axis_raw))
        if anorm <= 0.0:
            raise ValueError("axis must be nonzero")
        axis = tuple(v / anorm for v in axis_raw)
        diameter = float(self.diameter)
        hub_diameter = float(self.hub_diameter)
        if not math.isfinite(diameter) or diameter <= 0.0:
            raise ValueError("diameter must be positive and finite")
        if not math.isfinite(hub_diameter) or hub_diameter < 0.0 or hub_diameter >= 0.85 * diameter:
            raise ValueError("hub_diameter must satisfy 0 <= hub_diameter < 0.85 * diameter")
        if self.mirror_spin not in ("counter", "co", "none"):
            raise ValueError("mirror_spin must be 'counter', 'co', or 'none'")
        if self.loading not in ("conway_elliptic", "uniform"):
            raise ValueError("loading must be 'conway_elliptic' or 'uniform'")
        if self.coupling not in ("one_way", "two_way"):
            raise ValueError("coupling must be 'one_way' or 'two_way'")
        smooth = float(self.edge_smoothing)
        if not math.isfinite(smooth) or not (0.002 <= smooth <= 0.25):
            raise ValueError("edge_smoothing must be in [0.002, 0.25]")

        spin = int(self.spin)
        if spin not in (-1, 1):
            raise ValueError("spin must be +1 or -1")
        swirl = bool(self.swirl)

        J_val = None if self.J is None else float(self.J)
        rpm_val = None if self.rpm is None else float(self.rpm)
        vinf_val = None if self.vinf is None else float(self.vinf)
        if J_val is None and rpm_val is not None and vinf_val is not None:
            if rpm_val == 0.0 or vinf_val <= 0.0:
                raise ValueError("rpm must be nonzero and vinf > 0 when deriving J")
            J_val = 60.0 * vinf_val / (abs(rpm_val) * diameter)
        if J_val is not None and (not math.isfinite(J_val) or J_val <= 0.0):
            raise ValueError("J must be positive and finite")

        CT_val = None if self.CT is None else float(self.CT)
        CP_val = None if self.CP is None else float(self.CP)
        Tc_val = None if self.Tc is None else float(self.Tc)
        Qc_val = None if self.Qc is None else float(self.Qc)

        if CT_val is not None:
            if J_val is None:
                raise ValueError("J (or rpm + vinf) is required when CT is specified")
            if not math.isfinite(CT_val):
                raise ValueError("CT must be finite")
            Tc_calc = (8.0 / math.pi) * CT_val / (J_val * J_val)
            if Tc_val is not None and abs(Tc_val - Tc_calc) > 1e-9 * max(1.0, abs(Tc_calc)):
                raise ValueError("Specify either (CT, J) or Tc, not conflicting values")
            Tc_val = Tc_calc
            if CP_val is None and Qc_val is None:
                CP_val = 0.0
        elif Tc_val is None:
            Tc_val = 0.0

        if not swirl:
            Qc_val = 0.0
            if CP_val is not None and not math.isfinite(CP_val):
                raise ValueError("CP must be finite")
        elif CP_val is not None:
            if J_val is None:
                raise ValueError("J (or rpm + vinf) is required when CP is specified")
            if not math.isfinite(CP_val):
                raise ValueError("CP must be finite")
            Qc_calc = (8.0 / (math.pi * math.pi)) * CP_val / (J_val * J_val)
            if Qc_val is not None and abs(Qc_val - Qc_calc) > 1e-9 * max(1.0, abs(Qc_calc)):
                raise ValueError("Specify either (CP, J) or Qc, not conflicting values")
            Qc_val = Qc_calc
        elif Qc_val is None:
            Qc_val = 0.0

        if not math.isfinite(Tc_val) or not math.isfinite(Qc_val):
            raise ValueError("Tc and Qc must be finite")

        ct_curve = _normalize_curve(self.ct_curve, "ct_curve")
        cp_curve = _normalize_curve(self.cp_curve, "cp_curve")
        dCT_dJ = None if self.dCT_dJ is None else float(self.dCT_dJ)
        dCP_dJ = None if self.dCP_dJ is None else float(self.dCP_dJ)
        if (ct_curve is not None or cp_curve is not None or dCT_dJ is not None or dCP_dJ is not None) and J_val is None:
            raise ValueError("J (or rpm + vinf) is required when performance curves or slopes are specified")

        object.__setattr__(self, "center", center)
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "diameter", diameter)
        object.__setattr__(self, "hub_diameter", hub_diameter)
        object.__setattr__(self, "CT", CT_val)
        object.__setattr__(self, "CP", CP_val)
        object.__setattr__(self, "J", J_val)
        object.__setattr__(self, "rpm", rpm_val)
        object.__setattr__(self, "vinf", vinf_val)
        object.__setattr__(self, "Tc", float(Tc_val))
        object.__setattr__(self, "Qc", float(Qc_val))
        object.__setattr__(self, "spin", spin)
        object.__setattr__(self, "swirl", swirl)
        object.__setattr__(self, "edge_smoothing", smooth)
        object.__setattr__(self, "ct_curve", ct_curve)
        object.__setattr__(self, "cp_curve", cp_curve)
        object.__setattr__(self, "dCT_dJ", dCT_dJ)
        object.__setattr__(self, "dCP_dJ", dCP_dJ)
        object.__setattr__(self, "name", str(self.name))

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def hub_radius(self) -> float:
        return 0.5 * self.hub_diameter

    @property
    def area(self) -> float:
        return 0.25 * math.pi * self.diameter * self.diameter

    def to_dict(self) -> dict:
        out = dict(
            name=self.name,
            center=list(self.center),
            axis=list(self.axis),
            diameter=self.diameter,
            hub_diameter=self.hub_diameter,
            spin=self.spin,
            mirror_spin=self.mirror_spin,
            swirl=self.swirl,
            loading=self.loading,
            edge_smoothing=self.edge_smoothing,
            coupling=self.coupling,
        )
        if self.CT is not None:
            out["CT"] = self.CT
            out["CP"] = self.CP
            out["J"] = self.J
        else:
            out["Tc"] = self.Tc
            out["Qc"] = self.Qc
        if self.rpm is not None:
            out["rpm"] = self.rpm
        if self.vinf is not None:
            out["vinf"] = self.vinf
        if self.ct_curve is not None:
            out["ct_curve"] = [list(p) for p in self.ct_curve]
        if self.cp_curve is not None:
            out["cp_curve"] = [list(p) for p in self.cp_curve]
        if self.dCT_dJ is not None:
            out["dCT_dJ"] = self.dCT_dJ
        if self.dCP_dJ is not None:
            out["dCP_dJ"] = self.dCP_dJ
        return out

    @classmethod
    def from_dict(cls, data: Mapping) -> "ActuatorDisk":
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError("ActuatorDisk specification must be a mapping or ActuatorDisk")
        allowed = {
            "name", "center", "axis", "diameter", "hub_diameter",
            "CT", "CP", "J", "rpm", "vinf", "Tc", "Qc",
            "spin", "mirror_spin", "swirl", "loading", "edge_smoothing",
            "coupling", "ct_curve", "cp_curve", "dCT_dJ", "dCP_dJ",
        }
        kwargs = {k: v for k, v in data.items() if k in allowed and v is not None}
        return cls(**kwargs)


def coerce_disks(disks) -> tuple[ActuatorDisk, ...]:
    """Normalize None, a single disk/dict, or a sequence into a tuple of ActuatorDisk."""
    if not disks:
        return ()
    if isinstance(disks, (ActuatorDisk, Mapping)):
        return (ActuatorDisk.from_dict(disks),)
    return tuple(ActuatorDisk.from_dict(item) for item in disks)


def _disk_has_swirl(disk: ActuatorDisk) -> bool:
    """Return True if the disk can produce nonzero tangential swirl velocity."""
    if not disk.swirl:
        return False
    return (
        abs(disk.Qc) > 1e-15
        or disk.cp_curve is not None
        or (disk.dCP_dJ is not None and abs(disk.dCP_dJ) > 0.0)
    )


def _disks_are_mirror_pair(a: ActuatorDisk, b: ActuatorDisk) -> bool:
    """Return True if physical disks a and b are exact y=0 mirror images."""
    tol = 1e-9 * max(a.radius, b.radius, 1.0)
    if (abs(a.center[0] - b.center[0]) > tol
            or abs(a.center[1] + b.center[1]) > tol
            or abs(a.center[2] - b.center[2]) > tol):
        return False
    if (abs(a.axis[0] - b.axis[0]) > 1e-9
            or abs(a.axis[1] + b.axis[1]) > 1e-9
            or abs(a.axis[2] - b.axis[2]) > 1e-9):
        return False
    if (abs(a.diameter - b.diameter) > tol
            or abs(a.hub_diameter - b.hub_diameter) > tol
            or a.loading != b.loading
            or abs(a.edge_smoothing - b.edge_smoothing) > 1e-12
            or a.coupling != b.coupling):
        return False
    if abs(a.Tc - b.Tc) > 1e-12 * max(1.0, abs(a.Tc), abs(b.Tc)):
        return False
    if a.ct_curve != b.ct_curve or a.dCT_dJ != b.dCT_dJ:
        return False
    if (a.J is None) != (b.J is None):
        return False
    if a.J is not None and abs(a.J - b.J) > 1e-12 * max(1.0, abs(a.J), abs(b.J)):
        return False
    swirl_a, swirl_b = _disk_has_swirl(a), _disk_has_swirl(b)
    if swirl_a != swirl_b:
        return False
    if swirl_a:
        if a.spin != -b.spin:
            return False
        if abs(a.Qc - b.Qc) > 1e-12 * max(1.0, abs(a.Qc), abs(b.Qc)):
            return False
        if a.cp_curve != b.cp_curve or a.dCP_dJ != b.dCP_dJ:
            return False
    return True


def disks_symmetry_error(disks: Sequence[ActuatorDisk]) -> str | None:
    """Return an explanation string if disks break y=0 mirror symmetry, else None.

    Under the improper reflection R = diag(1, -1, 1), polar velocity components
    transform as V(R x) = R V(x), while axial swirl (angular velocity) flips sign.
    Half-domain symmetry=True therefore requires:
    - off-centerline swirling disks to be counter-rotating mirror pairs;
    - centerline disks to have zero lateral axis component (axis[1] == 0) and no
      active swirl;
    - any explicit off-centerline mirror_spin='none' disks to be paired with an
      exact counter-rotating mirror partner (equal thrust/geometry/curves).
    """
    unpaired: list[ActuatorDisk] = []
    for disk in coerce_disks(disks):
        off_center = abs(disk.center[1]) > 1e-9 * disk.radius
        if off_center:
            if disk.mirror_spin == "co" and _disk_has_swirl(disk):
                return (
                    f"Disk '{disk.name}' has co-rotating swirl (mirror_spin='co') off "
                    f"centerline (y={disk.center[1]:.4g}), which breaks y=0 mirror "
                    "symmetry and is incompatible with half-domain symmetry=True"
                )
            if disk.mirror_spin == "none":
                unpaired.append(disk)
        else:
            if abs(disk.axis[1]) > 1e-9:
                return (
                    f"Centerline disk '{disk.name}' has nonzero lateral axis component "
                    f"axis[1]={disk.axis[1]:.4g}, which breaks y=0 mirror symmetry and "
                    "is incompatible with half-domain symmetry=True"
                )
            if _disk_has_swirl(disk):
                return (
                    f"Centerline disk '{disk.name}' has active swirl (swirl=True, "
                    f"Qc={disk.Qc:.4g}), which breaks y=0 mirror symmetry (axial swirl "
                    "is antisymmetric across y=0) and is incompatible with half-domain "
                    "symmetry=True"
                )
    used = [False] * len(unpaired)
    for i, disk in enumerate(unpaired):
        if used[i]:
            continue
        matched = False
        for j in range(i + 1, len(unpaired)):
            if not used[j] and _disks_are_mirror_pair(disk, unpaired[j]):
                used[i] = used[j] = True
                matched = True
                break
        if not matched:
            return (
                f"Disk '{disk.name}' has mirror_spin='none' off centerline "
                f"(y={disk.center[1]:.4g}) without a matching counter-rotating mirror "
                "partner, which is incompatible with half-domain symmetry=True"
            )
    return None


def disks_compatible_with_symmetry(disks: Sequence[ActuatorDisk]) -> bool:
    """Return True if disks preserve y=0 mirror symmetry V(R x) = R V(x)."""
    return disks_symmetry_error(disks) is None


def expand_disks(disks: Sequence[ActuatorDisk], *, symmetry: bool = False) -> list[tuple[ActuatorDisk, bool, int]]:
    """Expand actuator disks with counter-rotating (default) y=0 symmetry mirrors.

    Any off-centerline disk (``|y| > 1e-9 * R``) with ``mirror_spin != 'none'``
    is mirrored across ``y = 0`` regardless of whether the wall mesh uses
    algebraic half-domain ``symmetry=True`` or full-span ``symmetry=False``
    (e.g. GRASS/CAD mirrored full-span wings).  Returned physical disks have
    ``mirror_spin='none'`` so ``expand_disks`` is strictly idempotent.

    Returns a list of ``(physical_disk, is_mirror, parent_index)`` tuples.
    Centerline disks (|y| <= 1e-9 * R) are never mirrored.
    """
    coerced = coerce_disks(disks)
    if symmetry:
        err = disks_symmetry_error(coerced)
        if err is not None:
            raise ValueError(err)
    out: list[tuple[ActuatorDisk, bool, int]] = []
    for idx, disk in enumerate(coerced):
        off_center = abs(disk.center[1]) > 1e-9 * disk.radius
        primary = replace(disk, mirror_spin="none") if disk.mirror_spin != "none" else disk
        out.append((primary, False, idx))
        if disk.mirror_spin == "none" or not off_center:
            continue
        mirror_spin = -disk.spin if disk.mirror_spin == "counter" else disk.spin
        mirrored = replace(
            disk,
            name=f"{disk.name}_mirror",
            center=(disk.center[0], -disk.center[1], disk.center[2]),
            axis=(disk.axis[0], -disk.axis[1], disk.axis[2]),
            spin=mirror_spin,
            mirror_spin="none",
        )
        out.append((mirrored, True, idx))
    return out


def _interp_curve_torch(curve: Sequence[tuple[float, float]], j_eff: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear interpolation on a (J, value) table with linear end extrapolation."""
    xs = j_eff.new_tensor([p[0] for p in curve])
    ys = j_eff.new_tensor([p[1] for p in curve])
    # Smoothly select segment index using detached value; linear inside segment is exact.
    jv = float(j_eff.detach())
    idx = 0
    for i in range(len(curve) - 2):
        if jv >= curve[i + 1][0]:
            idx = i + 1
    x0, x1 = xs[idx], xs[idx + 1]
    y0, y1 = ys[idx], ys[idx + 1]
    t = (j_eff - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def _radial_shape(r_tilde: torch.Tensor, radius: torch.Tensor, hub_radius: torch.Tensor,
                  delta_r: torch.Tensor, loading: str) -> torch.Tensor:
    """Smooth C-infinity radial loading envelope f_T(r_tilde)."""
    outer = _sigmoid_tanh((radius - r_tilde) / delta_r)
    if float(hub_radius.detach()) > 0.0:
        inner = _sigmoid_tanh((r_tilde - hub_radius) / delta_r)
        window = outer * inner
    else:
        window = outer
    if loading == "uniform":
        return window
    span = torch.clamp(radius - hub_radius, min=1e-9)
    r_star = (r_tilde - hub_radius) / span
    r_star_pos = torch.clamp(r_star, min=0.0, max=1.0)
    # Smooth elliptic/Goldstein-like Conway radial profile peaking near r* = 2/3.
    # eps^2 avoids infinite derivative at r* = 1 while changing profile < 0.05%.
    eps = 1e-3
    tip_factor = torch.sqrt(torch.clamp(1.0 - r_star_pos, min=0.0) + eps * eps) - eps
    return r_star_pos * torch.clamp(tip_factor, min=0.0) * window


def _disk_operating_tensors(disk: ActuatorDisk, freestream: torch.Tensor,
                            inflow: torch.Tensor | None,
                            param_override: Mapping[str, torch.Tensor] | None,
                            device) -> dict[str, torch.Tensor]:
    """Compute differentiable scalar/vector operating state for one physical disk."""
    ov = param_override or {}
    center = (ov["center"].to(device=device, dtype=DTYPE) if "center" in ov
              else torch.tensor(disk.center, dtype=DTYPE, device=device))
    axis_raw = (ov["axis"].to(device=device, dtype=DTYPE) if "axis" in ov
                else torch.tensor(disk.axis, dtype=DTYPE, device=device))
    axis = axis_raw / torch.linalg.vector_norm(axis_raw)
    diameter = (ov["diameter"].to(device=device, dtype=DTYPE) if "diameter" in ov
                else torch.tensor(disk.diameter, dtype=DTYPE, device=device))
    hub_diameter = (ov["hub_diameter"].to(device=device, dtype=DTYPE) if "hub_diameter" in ov
                    else torch.tensor(disk.hub_diameter, dtype=DTYPE, device=device))
    radius = 0.5 * diameter
    hub_radius = 0.5 * hub_diameter
    delta_r = disk.edge_smoothing * radius
    delta_x = disk.edge_smoothing * radius

    u_in_vec = freestream if inflow is None else inflow.to(device=device, dtype=DTYPE)
    u_a_inf = torch.clamp((freestream * axis).sum(), min=0.05)
    u_a_in = torch.clamp((u_in_vec * axis).sum(), min=0.05)
    u_perp_in = u_in_vec - (u_in_vec * axis).sum() * axis

    J_nom = (ov["J"].to(device=device, dtype=DTYPE) if "J" in ov
             else (None if disk.J is None else torch.tensor(disk.J, dtype=DTYPE, device=device)))
    J_eff = None if J_nom is None else J_nom * (u_a_in / u_a_inf)

    if "Tc" in ov:
        Tc = ov["Tc"].to(device=device, dtype=DTYPE)
        CT_eff = None if J_nom is None else Tc * (math.pi / 8.0) * (J_nom * J_nom)
    elif "CT" in ov or disk.CT is not None:
        CT_nom = (ov["CT"].to(device=device, dtype=DTYPE) if "CT" in ov
                  else torch.tensor(disk.CT, dtype=DTYPE, device=device))
        if disk.coupling == "two_way" and J_eff is not None:
            if disk.ct_curve is not None:
                CT_eff = _interp_curve_torch(disk.ct_curve, J_eff)
            elif disk.dCT_dJ is not None:
                CT_eff = CT_nom + disk.dCT_dJ * (J_eff - J_nom)
            else:
                CT_eff = CT_nom
        else:
            CT_eff = CT_nom
        Tc = (8.0 / math.pi) * CT_eff / (J_nom * J_nom)
    else:
        Tc = torch.tensor(disk.Tc, dtype=DTYPE, device=device)
        CT_eff = None

    if not disk.swirl:
        Qc = torch.tensor(0.0, dtype=DTYPE, device=device)
        CP_eff = None
    elif "Qc" in ov:
        Qc = ov["Qc"].to(device=device, dtype=DTYPE)
        CP_eff = None if J_nom is None else Qc * (math.pi * math.pi / 8.0) * (J_nom * J_nom)
    elif "CP" in ov or disk.CP is not None:
        CP_nom = (ov["CP"].to(device=device, dtype=DTYPE) if "CP" in ov
                  else torch.tensor(disk.CP, dtype=DTYPE, device=device))
        if disk.coupling == "two_way" and J_eff is not None:
            if disk.cp_curve is not None:
                CP_eff = _interp_curve_torch(disk.cp_curve, J_eff)
            elif disk.dCP_dJ is not None:
                CP_eff = CP_nom + disk.dCP_dJ * (J_eff - J_nom)
            else:
                CP_eff = CP_nom
        else:
            CP_eff = CP_nom
        Qc = (8.0 / (math.pi * math.pi)) * CP_eff / (J_nom * J_nom)
    else:
        Qc = torch.tensor(disk.Qc, dtype=DTYPE, device=device)
        CP_eff = None

    # Exact radial quadrature on [0, R + 4 * delta_r] for thrust & torque conservation.
    gl_x, gl_w = _gauss_legendre_unit(32, device)
    r_max = radius + 4.0 * delta_r
    r_q = gl_x * r_max
    dr_q = gl_w * r_max
    f_q = _radial_shape(r_q, radius, hub_radius, delta_r, disk.loading)
    I_T = torch.clamp((2.0 * math.pi * r_q * f_q * dr_q).sum(), min=1e-30)
    area_disk = math.pi * radius * radius
    c_T = Tc * area_disk / I_T
    dcp0_q = c_T * f_q
    radicand_q = torch.clamp(u_a_in * u_a_in + dcp0_q, min=0.04 * u_a_in * u_a_in)
    w_a_q = 0.5 * (-u_a_in + torch.sqrt(radicand_q))
    area_ann = torch.clamp(math.pi * (radius * radius - hub_radius * hub_radius), min=1e-30)
    w_a_mean = (2.0 * math.pi * r_q * w_a_q * dr_q).sum() / area_ann

    # Angular momentum conservation for swirl normalization.
    r_core = 0.05 * radius
    r_eff_q = torch.sqrt(r_q * r_q + r_core * r_core)
    v_th_base_q = f_q * (r_q * r_q / (r_q * r_q + r_core * r_core)) / r_eff_q
    I_Q = torch.clamp((2.0 * math.pi * r_q * r_q * (u_a_in + w_a_q) * v_th_base_q * dr_q).sum(), min=1e-30)
    # Q* in rho=1, U_inf=1 units = 0.5 * Qc * A_disk * R
    Q_star = 0.5 * Qc * area_disk * radius
    c_Q = Q_star / I_Q

    return dict(
        center=center, axis=axis, diameter=diameter, radius=radius,
        hub_diameter=hub_diameter, hub_radius=hub_radius,
        delta_r=delta_r, delta_x=delta_x, area_disk=area_disk,
        u_in_vec=u_in_vec, u_a_in=u_a_in, u_perp_in=u_perp_in,
        J_nom=J_nom, J_eff=J_eff, CT_eff=CT_eff, CP_eff=CP_eff,
        Tc=Tc, Qc=Qc, c_T=c_T, c_Q=c_Q, w_a_mean=w_a_mean,
        r_core=r_core, Q_star=Q_star,
    )


def evaluate_disk_field(disks: Sequence[ActuatorDisk], points: torch.Tensor,
                        freestream: torch.Tensor, *, symmetry: bool = False,
                        inflows: Sequence[torch.Tensor | None] | None = None,
                        param_overrides: Sequence[Mapping[str, torch.Tensor] | None] | None = None,
                        exclude_physical_index: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate combined actuator disk velocity (N, 3) and total-pressure jump dCp0 (N,).

    All arithmetic is pure PyTorch FP64 and differentiable w.r.t. ``points``,
    ``freestream``, ``inflows``, and ``param_overrides``.
    """
    pts = points.to(dtype=DTYPE)
    device = pts.device
    vel = torch.zeros_like(pts)
    dcp0 = torch.zeros(pts.shape[:-1], dtype=DTYPE, device=device)
    expanded = expand_disks(disks, symmetry=symmetry)
    if not expanded:
        return vel, dcp0
    U = freestream.to(device=device, dtype=DTYPE)

    for phys_idx, (disk, is_mirror, parent_idx) in enumerate(expanded):
        if exclude_physical_index is not None and phys_idx == exclude_physical_index:
            continue
        inflow = None if inflows is None else inflows[phys_idx]
        ov = None
        if param_overrides is not None and param_overrides[parent_idx] is not None:
            raw_ov = dict(param_overrides[parent_idx])
            if is_mirror:
                sign_y = U.new_tensor([1.0, -1.0, 1.0])
                if "center" in raw_ov:
                    raw_ov["center"] = raw_ov["center"] * sign_y
                if "axis" in raw_ov:
                    raw_ov["axis"] = raw_ov["axis"] * sign_y
            ov = raw_ov

        op = _disk_operating_tensors(disk, U, inflow, ov, device)
        Tc = op["Tc"]
        Qc = op["Qc"]
        # Exact zero shortcut when neither thrust nor torque requires grad and both vanish.
        if (not Tc.requires_grad and not Qc.requires_grad
                and float(Tc.detach()) == 0.0 and float(Qc.detach()) == 0.0):
            continue

        center = op["center"]
        axis = op["axis"]
        radius = op["radius"]
        hub_radius = op["hub_radius"]
        delta_r = op["delta_r"]
        delta_x = op["delta_x"]
        u_a_in = op["u_a_in"]
        w_a_mean = op["w_a_mean"]

        rel = pts - center
        x_a = (rel * axis).sum(dim=-1)
        d_perp = rel - x_a.unsqueeze(-1) * axis
        eps_r = 1e-6 * radius
        r = torch.sqrt((d_perp * d_perp).sum(dim=-1) + eps_r * eps_r)
        e_r = d_perp / r.unsqueeze(-1)
        e_th = torch.linalg.cross(axis.expand_as(e_r), e_r)

        # Conway / semi-infinite vortex cylinder axial factor s(x_a) and s'(x_a).
        denom_x = torch.sqrt(x_a * x_a + radius * radius)
        s_x = 0.5 * (1.0 + x_a / denom_x)
        ds_dx = 0.5 * (radius * radius) / (denom_x * denom_x * denom_x)

        # Mass-conserving slipstream radius R_s(x_a) and d(ln R_s)/dx_a.
        u_jet_mean = torch.clamp(u_a_in + 2.0 * s_x * w_a_mean, min=0.1 * u_a_in)
        r_s = radius * torch.sqrt(torch.clamp(u_a_in + w_a_mean, min=0.1 * u_a_in) / u_jet_mean)
        dln_rs_dx = -w_a_mean * ds_dx / u_jet_mean

        # Streamtube-mapped disk radius.
        r_tilde = r * (radius / r_s)
        f_t = _radial_shape(r_tilde, radius, hub_radius, delta_r, disk.loading)
        dcp0_disk = op["c_T"] * f_t
        radicand = torch.clamp(u_a_in * u_a_in + dcp0_disk, min=0.04 * u_a_in * u_a_in)
        w_a = 0.5 * (-u_a_in + torch.sqrt(radicand))

        v_a = 2.0 * s_x * w_a

        # 1D mean-streamtube contraction inside (pointwise divergence-free for uniform
        # loading; engineering slipstream approximation for radial conway_elliptic
        # profiles) blended into a smooth 1/r^2 exterior radial decay.
        v_r_in = (u_a_in + v_a) * r * dln_rs_dx
        v_r_edge = u_jet_mean * r_s * dln_rs_dx
        v_r_out = v_r_edge * (r_s * r_s) / (r * r + eps_r * eps_r)
        w_out = _sigmoid_tanh((r_s - r) / delta_r)
        v_r = w_out * v_r_in + (1.0 - w_out) * v_r_out

        # Downstream axial step H(x_a) for swirl & Bernoulli total-pressure jump.
        h_x = _sigmoid_tanh(x_a / delta_x)
        if disk.swirl:
            r_core = op["r_core"]
            r_eff = torch.sqrt(r_tilde * r_tilde + r_core * r_core)
            v_th_base = f_t * (r_tilde * r_tilde / (r_tilde * r_tilde + r_core * r_core)) / r_eff
            v_th = float(disk.spin) * h_x * (radius / r_s) * op["c_Q"] * v_th_base
            vel = vel + v_a.unsqueeze(-1) * axis + v_r.unsqueeze(-1) * e_r + v_th.unsqueeze(-1) * e_th
        else:
            vel = vel + v_a.unsqueeze(-1) * axis + v_r.unsqueeze(-1) * e_r
        dcp0 = dcp0 + h_x * dcp0_disk

    return vel, dcp0


def disk_quadrature_points(disk: ActuatorDisk, *, n_radial: int = 4, n_theta: int = 8,
                           device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Area-weighted quadrature points (M, 3) and normalized weights (M,) on a disk."""
    dev_key = str(torch.device(device))
    hr_ratio = round(disk.hub_radius / disk.radius, 8)
    key = (int(n_radial), int(n_theta), hr_ratio, dev_key)
    cached = _DISK_QUAD_CACHE.get(key)
    if cached is None:
        gl_u, gl_w = _gauss_legendre_unit(n_radial, device)
        # Area-uniform mapping u in [0, 1] -> r^2 = Rh^2 + u*(R^2 - Rh^2)
        r_norm = torch.sqrt(hr_ratio * hr_ratio + gl_u * (1.0 - hr_ratio * hr_ratio))
        theta = torch.arange(n_theta, dtype=DTYPE, device=device) * (2.0 * math.pi / n_theta)
        rr = r_norm[:, None].expand(n_radial, n_theta).reshape(-1)
        tt = theta[None, :].expand(n_radial, n_theta).reshape(-1)
        ww = (gl_w[:, None].expand(n_radial, n_theta) / float(n_theta)).reshape(-1)
        ww = ww / ww.sum()
        cached = (rr, tt, ww)
        _DISK_QUAD_CACHE[key] = cached
    rr, tt, ww = cached
    axis = torch.tensor(disk.axis, dtype=DTYPE, device=device)
    center = torch.tensor(disk.center, dtype=DTYPE, device=device)
    ref = torch.tensor([0.0, 0.0, 1.0] if abs(disk.axis[2]) < 0.9 else [0.0, 1.0, 0.0],
                       dtype=DTYPE, device=device)
    e1 = torch.linalg.cross(axis, ref)
    e1 = e1 / torch.linalg.vector_norm(e1)
    e2 = torch.linalg.cross(axis, e1)
    pts = (center[None, :]
           + (disk.radius * rr * torch.cos(tt))[:, None] * e1[None, :]
           + (disk.radius * rr * torch.sin(tt))[:, None] * e2[None, :])
    return pts, ww


def _single_layer_block(t: torch.Tensor, X: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Exact analytic constant-source single-layer potential S(X, T) = (1/4pi) int_T (1/r) dS.

    Uses Wilton (1984) / Graglia (1993) formula sharing the exact edge-gap
    stabilization of ``panel.p1_assembly_torch._doublet_block``:

        S(x, T) = (1/4pi) sum_e (r_k . out_e) * log1p(2 l_e / gap_e) - h * D(x, T)

    Returns shape ``(len(X), len(t))``.
    """
    e1 = t[:, 1] - t[:, 0]
    e2 = t[:, 2] - t[:, 0]
    raw = torch.linalg.cross(e1, e2)
    scale = torch.linalg.vector_norm(raw, dim=1)
    normal = raw / scale[:, None]

    r = t[None, :, :, :] - X[:, None, None, :]
    L = torch.linalg.vector_norm(r, dim=3)
    a, b, c = r[:, :, 0], r[:, :, 1], r[:, :, 2]
    den = (L[:, :, 0] * L[:, :, 1] * L[:, :, 2]
           + (a * b).sum(dim=2) * L[:, :, 2]
           + (b * c).sum(dim=2) * L[:, :, 0]
           + (c * a).sum(dim=2) * L[:, :, 1])
    D = -2.0 * torch.atan2((a * torch.linalg.cross(b, c)).sum(dim=2), den) / (4.0 * math.pi)
    h = ((X[:, None, :] - t[None, :, 0, :]) * normal[None]).sum(dim=2)

    edge_sum = torch.zeros_like(D)
    for k, l in ((0, 1), (1, 2), (2, 0)):
        edge = t[:, l] - t[:, k]
        ll = torch.linalg.vector_norm(edge, dim=1)
        out = torch.linalg.cross(edge / ll[:, None], normal)
        rk, rl = r[:, :, k], r[:, :, l]
        dotr = (rk * rl).sum(dim=2)
        product = L[:, :, k] * L[:, :, l]
        op = dotr < 0.0
        cr = torch.linalg.cross(rk, rl)
        cr2 = (cr * cr).sum(dim=2)
        plus = torch.where(op, cr2 / torch.where(op, product - dotr, torch.ones_like(product)),
                           product + dotr)
        gap = 2.0 * plus / (L[:, :, k] + L[:, :, l] + ll[None])
        d_e = (rk * out[None]).sum(dim=2)
        edge_sum = edge_sum + d_e * torch.log1p(2.0 * ll[None] / gap)

    hD = h * D
    if mask is not None:
        hD = torch.where(mask, torch.zeros_like(hD), hD)
    return edge_sum / (4.0 * math.pi) - hD


def weak_source_rhs(triangles: torch.Tensor, sigma: torch.Tensor,
                    points: torch.Tensor, test_weights: torch.Tensor,
                    target_dofs: torch.Tensor, ndof: int, *,
                    self_faces: bool = True, target_face_offset: int = 0,
                    face_chunk: int = 64, target_chunk: int = 512,
                    device=None, checkpoint_blocks: bool = True) -> torch.Tensor:
    """Assemble weak P1 projection of single-layer source potential S_weak(sigma).

    Computes ``rhs[i] = sum_{f,q} test_weights[f,q,k(i)] * sum_s S(points[f,q], T_s) * sigma[s]``.
    Fully differentiable w.r.t. ``triangles``, ``sigma``, ``points``, and ``test_weights``.
    """
    tri = torch.as_tensor(triangles, dtype=DTYPE, device=device)
    sig = torch.as_tensor(sigma, dtype=DTYPE, device=tri.device).reshape(-1)
    pts = torch.as_tensor(points, dtype=DTYPE, device=tri.device)
    wts = torch.as_tensor(test_weights, dtype=DTYPE, device=tri.device)
    tdofs = torch.as_tensor(target_dofs, dtype=torch.long, device=tri.device)
    ntarget, nq = pts.shape[:2]
    nsource = tri.shape[0]
    out = torch.zeros(ndof, dtype=DTYPE, device=tri.device)
    if ntarget == 0 or nsource == 0:
        return out

    # Skip strictly zero-source faces during forward-only runs to save work on unblown panels.
    use_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (tri, sig, pts, wts)
    )
    if not use_grad:
        active = torch.nonzero(sig.abs() > 1e-15, as_tuple=False).reshape(-1)
        if active.numel() == 0:
            return out
        tri_active = tri[active]
        sig_active = sig[active]
        src_ids_active = active
    else:
        tri_active = tri
        sig_active = sig
        src_ids_active = torch.arange(nsource, dtype=torch.long, device=tri.device)

    n_act = int(tri_active.shape[0])

    def _chunk_pot(t_sub, x_sub, s_sub, mask_sub):
        return _single_layer_block(t_sub, x_sub, mask_sub) @ s_sub

    from contextlib import nullcontext
    with (nullcontext() if use_grad else torch.no_grad()):
        for f0 in range(0, ntarget, target_chunk):
            f1 = min(ntarget, f0 + target_chunk)
            x_flat = pts[f0:f1].reshape(-1, 3)
            phi_flat = torch.zeros(len(x_flat), dtype=DTYPE, device=tri.device)
            if self_faces:
                t_face_ids = torch.arange(target_face_offset + f0, target_face_offset + f1,
                                          dtype=torch.long, device=tri.device).repeat_interleave(nq)
            for s0 in range(0, n_act, face_chunk):
                s1 = min(n_act, s0 + face_chunk)
                mask = (t_face_ids[:, None] == src_ids_active[None, s0:s1]) if self_faces else None
                if use_grad and checkpoint_blocks:
                    phi_chunk = torch.utils.checkpoint.checkpoint(
                        _chunk_pot, tri_active[s0:s1], x_flat, sig_active[s0:s1], mask,
                        use_reentrant=False,
                    )
                else:
                    phi_chunk = _chunk_pot(tri_active[s0:s1], x_flat, sig_active[s0:s1], mask)
                phi_flat = phi_flat + phi_chunk
            phi = phi_flat.reshape(f1 - f0, nq)
            contrib = torch.einsum("fqk,fq->fk", wts[f0:f1], phi)
            out = out.index_add(0, tdofs[f0:f1].reshape(-1), contrib.reshape(-1))
    return out


def summarize_propulsion(disks: Sequence[ActuatorDisk], freestream: torch.Tensor,
                         lift_dir: torch.Tensor, ref_area: float, ref_chord: float,
                         ref_point: torch.Tensor, *, symmetry: bool = False,
                         inflows: Sequence[torch.Tensor | None] | None = None,
                         coupling_iterations: int = 0,
                         coupling_residual: float = 0.0,
                         airframe_CL: float = 0.0,
                         airframe_CD: float = 0.0,
                         airframe_CM_y: float = 0.0) -> dict:
    """Compute separate propulsion force/moment/power accounting (full-aircraft coefficients).

    Airframe CL/CD_pressure/CM_y remain pure airframe; this dict supplies both
    per-disk quantities and thrust-plus-airframe totals for convenience.
    """
    device = freestream.device
    U = freestream.to(dtype=DTYPE, device=device)
    L = lift_dir.to(dtype=DTYPE, device=device)
    rp = ref_point.to(dtype=DTYPE, device=device)
    expanded = expand_disks(disks, symmetry=symmetry)
    disk_rows = []
    thrust_force_sum = torch.zeros(3, dtype=DTYPE, device=device)
    normal_force_sum = torch.zeros(3, dtype=DTYPE, device=device)
    moment_thrust_sum = torch.zeros(3, dtype=DTYPE, device=device)
    moment_total_sum = torch.zeros(3, dtype=DTYPE, device=device)
    total_power = 0.0

    for phys_idx, (disk, is_mirror, _) in enumerate(expanded):
        inflow = None if inflows is None else inflows[phys_idx]
        op = _disk_operating_tensors(disk, U, inflow, None, device)
        Tc = float(op["Tc"].detach())
        Qc = float(op["Qc"].detach())
        area_d = float(op["area_disk"].detach())
        u_a_in = float(op["u_a_in"].detach())
        w_a_mean = float(op["w_a_mean"].detach())
        axis = op["axis"]
        center = op["center"]
        u_perp = op["u_perp_in"]

        # Force vectors normalized by q_inf = 0.5 * rho * U_inf^2 (same units as state["force"]).
        f_thrust = -(Tc * area_d) * axis
        f_normal = (2.0 * area_d * w_a_mean) * u_perp
        f_total = f_thrust + f_normal
        arm = center - rp
        m_thrust = torch.linalg.cross(arm, f_thrust)
        m_total = torch.linalg.cross(arm, f_total)

        thrust_force_sum = thrust_force_sum + f_thrust
        normal_force_sum = normal_force_sum + f_normal
        moment_thrust_sum = moment_thrust_sum + m_thrust
        moment_total_sum = moment_total_sum + m_total

        thrust_star = 0.5 * Tc * area_d  # T / (rho * U_inf^2)
        torque_star = float(op["Q_star"].detach()) if disk.swirl else 0.0
        J_nom = None if op["J_nom"] is None else float(op["J_nom"].detach())
        J_eff = None if op["J_eff"] is None else float(op["J_eff"].detach())
        if disk.swirl and J_nom is not None and torque_star > 0.0:
            omega_star = 2.0 * math.pi / (J_nom * disk.diameter)
            power_star = torque_star * omega_star
        else:
            power_star = thrust_star * (u_a_in + w_a_mean)
        total_power += power_star
        eta_prop = (thrust_star * u_a_in / power_star) if power_star > 1e-12 else None

        disk_rows.append(dict(
            name=disk.name,
            is_mirror=bool(is_mirror),
            center=list(disk.center),
            axis=list(disk.axis),
            diameter=disk.diameter,
            hub_diameter=disk.hub_diameter,
            spin=disk.spin,
            swirl=bool(disk.swirl),
            coupling=disk.coupling,
            loading=disk.loading,
            CT=None if op["CT_eff"] is None else float(op["CT_eff"].detach()),
            CP=None if op["CP_eff"] is None else float(op["CP_eff"].detach()),
            J=J_nom,
            J_eff=J_eff,
            rpm=disk.rpm,
            vinf=disk.vinf,
            Tc=Tc,
            Qc=Qc,
            u_inflow=op["u_in_vec"].detach().cpu().tolist(),
            u_axial_in=u_a_in,
            w_axial_mean=w_a_mean,
            thrust_force=f_thrust.detach().cpu().tolist(),
            normal_force=f_normal.detach().cpu().tolist(),
            torque=torque_star,
            power=power_star,
            eta_prop=eta_prop,
        ))

    total_prop_force = thrust_force_sum + normal_force_sum
    cl_thrust = float((thrust_force_sum * L).sum().detach()) / ref_area
    cd_thrust = float((thrust_force_sum * U).sum().detach()) / ref_area
    cm_thrust = float(moment_thrust_sum[1].detach()) / (ref_area * ref_chord)
    cl_prop = float((total_prop_force * L).sum().detach()) / ref_area
    cd_prop = float((total_prop_force * U).sum().detach()) / ref_area
    cm_prop = float(moment_total_sum[1].detach()) / (ref_area * ref_chord)
    has_two_way = any(d.coupling == "two_way" for d in coerce_disks(disks))

    return dict(
        n_disks=len(coerce_disks(disks)),
        n_physical_disks=len(expanded),
        coupling="two_way" if has_two_way else "one_way",
        coupling_iterations=int(coupling_iterations),
        coupling_residual=float(coupling_residual),
        thrust_force=thrust_force_sum.detach().cpu().tolist(),
        normal_force=normal_force_sum.detach().cpu().tolist(),
        total_force=total_prop_force.detach().cpu().tolist(),
        CL_thrust=cl_thrust,
        CD_thrust=cd_thrust,
        CM_y_thrust=cm_thrust,
        CL_prop=cl_prop,
        CD_prop=cd_prop,
        CM_y_prop=cm_prop,
        CL_total=float(airframe_CL) + cl_prop,
        CD_total=float(airframe_CD) + cd_prop,
        CM_y_total=float(airframe_CM_y) + cm_prop,
        total_power=total_power,
        disks=disk_rows,
    )


def exterior_perturbation_velocity(mesh, mu: torch.Tensor, gamma: torch.Tensor,
                                   points: torch.Tensor, *,
                                   sigma_disk: torch.Tensor | None = None,
                                   step_fraction: float = 1e-4,
                                   device=None,
                                   include_wake: bool = True) -> torch.Tensor:
    """Evaluate body (+ wake + wall source) perturbation velocity grad(phi) at exterior points.

    Uses exact analytic P1 doublet potential + analytic constant-source single-layer
    potential with centered finite differences in pure PyTorch FP64.
    """
    from .p1_assembly_torch import _doublet_block

    pts = torch.as_tensor(points, dtype=DTYPE, device=device).reshape(-1, 3)
    dev = pts.device
    n_pts = int(pts.shape[0])
    if n_pts == 0:
        return pts.new_zeros((0, 3))

    step = float(step_fraction) * float(mesh.reference_chord)
    eye = torch.eye(3, dtype=DTYPE, device=dev)
    signs = torch.tensor([-1.0, 1.0], dtype=DTYPE, device=dev)
    probes = (pts[:, None, None, :] + step * signs[None, None, :, None] * eye[None, :, None, :]).reshape(-1, 3)
    n_probes = int(probes.shape[0])

    xyz = torch.as_tensor(mesh.xyz, dtype=DTYPE, device=dev)
    faces = torch.as_tensor(mesh.faces, dtype=torch.long, device=dev)
    wall_tris = xyz[faces]
    dof_face = torch.as_tensor(mesh.dof_face, dtype=torch.long, device=dev)
    mu_t = torch.as_tensor(mu, dtype=DTYPE, device=dev)
    mu_face = mu_t[dof_face]
    sig_t = None if sigma_disk is None else torch.as_tensor(sigma_disk, dtype=DTYPE, device=dev).reshape(-1)

    phi = torch.zeros(n_probes, dtype=DTYPE, device=dev)
    chunk_s = 128 if dev.type == "cuda" else 64
    chunk_p = 512 if dev.type == "cuda" else 256
    for p0 in range(0, n_probes, chunk_p):
        p1 = min(n_probes, p0 + chunk_p)
        X = probes[p0:p1]
        acc = torch.zeros(p1 - p0, dtype=DTYPE, device=dev)
        for s0 in range(0, len(wall_tris), chunk_s):
            s1 = min(len(wall_tris), s0 + chunk_s)
            t_sub = wall_tris[s0:s1]
            rows = _doublet_block(t_sub, X, None, check=False)
            acc = acc + torch.einsum("pfk,fk->p", rows, mu_face[s0:s1])
            if sig_t is not None:
                s_sub = sig_t[s0:s1]
                if bool((s_sub.abs() > 1e-15).any()):
                    acc = acc + _single_layer_block(t_sub, X, None) @ s_sub
        phi[p0:p1] = phi[p0:p1] + acc

    if include_wake and mesh.groups:
        gamma_t = torch.as_tensor(gamma, dtype=DTYPE, device=dev)
        offset = 0
        for g in mesh.groups:
            ng = int(g.gamma_hat.shape[1])
            g_gamma = gamma_t[offset:offset + ng]
            offset += ng
            w_xyz = torch.as_tensor(g.wake_xyz, dtype=DTYPE, device=dev)
            w_faces = torch.as_tensor(g.wake_faces, dtype=torch.long, device=dev)
            if len(w_faces) == 0:
                continue
            ghat = torch.as_tensor(g.gamma_hat, dtype=DTYPE, device=dev)
            w_mu = (ghat @ g_gamma)[w_faces]
            w_tris = w_xyz[w_faces]
            for p0 in range(0, n_probes, chunk_p):
                p1 = min(n_probes, p0 + chunk_p)
                X = probes[p0:p1]
                acc = torch.zeros(p1 - p0, dtype=DTYPE, device=dev)
                for s0 in range(0, len(w_tris), chunk_s):
                    s1 = min(len(w_tris), s0 + chunk_s)
                    rows = _doublet_block(w_tris[s0:s1], X, None, check=False)
                    acc = acc + torch.einsum("pfk,fk->p", rows, w_mu[s0:s1])
                phi[p0:p1] = phi[p0:p1] + acc

    phi_3 = phi.reshape(n_pts, 3, 2)
    return (phi_3[:, :, 1] - phi_3[:, :, 0]) / (2.0 * step)


def compute_two_way_inflows(mesh, disks: Sequence[ActuatorDisk], mu: torch.Tensor,
                            gamma: torch.Tensor, freestream: torch.Tensor, *,
                            symmetry: bool = False,
                            current_inflows: Sequence[torch.Tensor | None] | None = None,
                            sigma_disk: torch.Tensor | None = None,
                            n_radial: int = 4, n_theta: int = 8,
                            device="cpu") -> list[torch.Tensor]:
    """Compute effective area-averaged inflow U_in for each physical disk.

    Includes freestream + wing/body/wake induced velocity + mutual induction from
    other physical disks (excluding each disk's own self-induction).
    """
    dev = torch.device(device)
    U = freestream.to(dtype=DTYPE, device=dev)
    expanded = expand_disks(disks, symmetry=symmetry)
    inflows_out: list[torch.Tensor | None] = [None] * len(expanded)
    sign_y = torch.tensor([1.0, -1.0, 1.0], dtype=DTYPE, device=dev)

    # Probe non-mirror two-way disks; mirror partners inherit reflected inflow exactly.
    parent_inflow: dict[int, torch.Tensor] = {}
    probe_meta: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
    all_pts = []
    for phys_idx, (disk, is_mirror, parent_idx) in enumerate(expanded):
        if disk.coupling != "two_way":
            inflows_out[phys_idx] = U
            continue
        if symmetry and is_mirror and parent_idx in parent_inflow:
            continue
        if symmetry and is_mirror:
            continue
        pts, wts = disk_quadrature_points(disk, n_radial=n_radial, n_theta=n_theta, device=dev)
        probe_meta.append((phys_idx, parent_idx, pts, wts))
        all_pts.append(pts)

    if all_pts:
        cat_pts = torch.cat(all_pts, dim=0)
        with torch.no_grad():
            v_bw = exterior_perturbation_velocity(
                mesh, mu, gamma, cat_pts, sigma_disk=sigma_disk, device=dev,
            )
        cursor = 0
        for phys_idx, parent_idx, pts, wts in probe_meta:
            m = int(pts.shape[0])
            v_local = v_bw[cursor:cursor + m]
            cursor += m
            # Add mutual induction from all OTHER physical disks (excluding self).
            if len(expanded) > 1:
                with torch.no_grad():
                    v_other, _ = evaluate_disk_field(
                        disks, pts, U, symmetry=symmetry,
                        inflows=current_inflows,
                        exclude_physical_index=phys_idx,
                    )
                v_local = v_local + v_other
            u_avg = U + (wts[:, None] * v_local).sum(dim=0)
            inflows_out[phys_idx] = u_avg
            parent_inflow[parent_idx] = u_avg

    for phys_idx, (disk, is_mirror, parent_idx) in enumerate(expanded):
        if inflows_out[phys_idx] is None:
            if symmetry and is_mirror and parent_idx in parent_inflow:
                inflows_out[phys_idx] = parent_inflow[parent_idx] * sign_y
            else:
                inflows_out[phys_idx] = U
    return inflows_out


def disk_exterior_velocity(mesh, disks: Sequence[ActuatorDisk], freestream: torch.Tensor,
                           points: torch.Tensor, *, symmetry: bool = False,
                           inflows: Sequence[torch.Tensor | None] | None = None,
                           step_fraction: float = 1e-4, device="cpu") -> torch.Tensor:
    """Total disk contribution to exterior velocity: v_disk(x) + grad S_S[v_disk . n](x).

    Pure PyTorch FP64; safe for both CPU and CUDA free-wake convection.
    """
    disk_tuple = coerce_disks(disks)
    pts = torch.as_tensor(points, dtype=DTYPE, device=device).reshape(-1, 3)
    dev = pts.device
    if not disk_tuple or len(pts) == 0:
        return pts.new_zeros((len(pts), 3))
    U = freestream.to(dtype=DTYPE, device=dev)
    with torch.no_grad():
        v_direct, _ = evaluate_disk_field(disk_tuple, pts, U, symmetry=symmetry, inflows=inflows)

        xyz = torch.as_tensor(mesh.xyz, dtype=DTYPE, device=dev)
        faces = torch.as_tensor(mesh.faces, dtype=torch.long, device=dev)
        tris = xyz[faces]
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        raw = torch.linalg.cross(e1, e2)
        normals = raw / torch.linalg.vector_norm(raw, dim=1, keepdim=True)
        centers = tris.mean(dim=1)
        v_wall, _ = evaluate_disk_field(disk_tuple, centers, U, symmetry=symmetry, inflows=inflows)
        sigma = (v_wall * normals).sum(dim=1)
        active = torch.nonzero(sigma.abs() > 1e-15, as_tuple=False).reshape(-1)
        if active.numel() == 0:
            return v_direct

        tris_act = tris[active]
        sig_act = sigma[active]
        step = float(step_fraction) * float(mesh.reference_chord)
        eye = torch.eye(3, dtype=DTYPE, device=dev)
        signs = torch.tensor([-1.0, 1.0], dtype=DTYPE, device=dev)
        probes = (pts[:, None, None, :] + step * signs[None, None, :, None] * eye[None, :, None, :]).reshape(-1, 3)
        n_probes = int(probes.shape[0])
        phi = torch.zeros(n_probes, dtype=DTYPE, device=dev)
        chunk_s = 128 if dev.type == "cuda" else 64
        chunk_p = 512 if dev.type == "cuda" else 256
        for p0 in range(0, n_probes, chunk_p):
            p1 = min(n_probes, p0 + chunk_p)
            X = probes[p0:p1]
            acc = torch.zeros(p1 - p0, dtype=DTYPE, device=dev)
            for s0 in range(0, len(tris_act), chunk_s):
                s1 = min(len(tris_act), s0 + chunk_s)
                acc = acc + _single_layer_block(tris_act[s0:s1], X, None) @ sig_act[s0:s1]
            phi[p0:p1] = acc
        phi_3 = phi.reshape(len(pts), 3, 2)
        v_src = (phi_3[:, :, 1] - phi_3[:, :, 0]) / (2.0 * step)
        return v_direct + v_src


