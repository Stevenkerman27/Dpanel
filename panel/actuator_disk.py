"""Conway (1995) exact closed-form linearized actuator disk model (pure PyTorch FP64).

Couples axisymmetric propeller / ducted-fan slipstreams (exact solenoidal
oblate-spheroidal axial and radial induction, angular-momentum-conserving
swirl, and Bernoulli total-pressure jump) into DPanel's Dirichlet P1 Galerkin
solver via exact velocity decomposition:

    u = U_inf + v_disk + grad(phi),   mu = Phi_inf + phi

Every loading mode is built from exact closed-form half-integer Conway (1995)
solutions in oblate spheroidal coordinates (strictly div(v_disk) = 0 everywhere
in R^3 and curl(v_disk) = 0 outside the slipstream, C^1 smooth with no elliptic
integrals or rim singularities).  Wall impermeability modifies only the
right-hand side via the exact analytic triangle single-layer source potential:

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
_CONWAY_BASIS_CACHE: dict[tuple[str, float, float, str], tuple] = {}

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT2 = math.sqrt(2.0)


def _build_large_mu_coeffs(n: int, c0: float, terms: int = 12) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Exact 2F1 asymptotic series coefficients for q_hat_n(mu) and d_hat_n(mu)."""
    cq: list[float] = []
    cd: list[float] = []
    coeff = c0
    for j in range(terms):
        cq.append(coeff)
        cd.append((n + 1 + 2 * j) * coeff)
        coeff = coeff * (-(0.5 * (n + 1) + j) * (0.5 * (n + 2) + j) / ((n + 1.5 + j) * (j + 1.0)))
    return tuple(cq), tuple(cd)


_C_Q1, _C_D1 = _build_large_mu_coeffs(1, 1.0 / 3.0)
_C_Q3, _C_D3 = _build_large_mu_coeffs(3, 3.0 / 35.0)
_C_Q5, _C_D5 = _build_large_mu_coeffs(5, 5.0 / 231.0)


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
        if any(v is not None and not math.isfinite(v) for v in (dCT_dJ, dCP_dJ)):
            raise ValueError("Performance slopes must be finite")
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
        else:
            out["Tc"] = self.Tc
        if self.CP is not None:
            out["CP"] = self.CP
        else:
            out["Qc"] = self.Qc
        if self.J is not None:
            out["J"] = self.J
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


def _smoothstep5(t: torch.Tensor) -> torch.Tensor:
    tc = torch.clamp(t, min=0.0, max=1.0)
    return tc * tc * tc * (tc * (tc * 6.0 - 15.0) + 10.0)


def _radial_target_unit(r_norm: torch.Tensor, loading: str, hr: torch.Tensor,
                        hr_val: float, edge_smoothing: float) -> tuple[torch.Tensor, float]:
    """Smooth C^2 nonnegative dimensionless radial loading envelope w_target(r / R).

    Vanishes identically with zero 1st & 2nd derivatives for r <= R_h and r >= R_max,
    avoiding any non-smooth clamp kinks in dCp0 or swirl autograd.
    """
    if loading == "conway_elliptic":
        r_max_ratio = 1.0
        if hr_val <= 0.0 and not bool(hr.requires_grad):
            r2 = r_norm * r_norm
            inside = r2 < 1.0
            omr2 = torch.where(inside, 1.0 - r2, torch.ones_like(r2))
            return torch.where(inside, r2 * omr2 * torch.sqrt(omr2), torch.zeros_like(r2)), r_max_ratio
        w_tip = min(3.5 * float(edge_smoothing), 0.25 * max(1.0 - hr_val, 0.05))
        w_hub = min(2.0 * float(edge_smoothing), 0.15 * max(1.0 - hr_val, 0.05))
        s = torch.clamp((r_norm - hr) / torch.clamp(1.0 - hr, min=1e-6), min=0.0, max=1.0)
        core = s * torch.sqrt(torch.clamp(1.0 - s, min=0.0) + 0.005)
        y = core * _smoothstep5((1.0 - r_norm) / w_tip)
        if hr_val > 0.0 or bool(hr.requires_grad):
            y = y * _smoothstep5((r_norm - hr) / w_hub)
        return y, r_max_ratio

    w_tr = min(4.0 * float(edge_smoothing), 0.45 * max(1.0 - hr_val, 0.05))
    r_max_ratio = 1.0 + 0.5 * w_tr
    outer = _smoothstep5((r_max_ratio - r_norm) / w_tr)
    if hr_val > 0.0 or bool(hr.requires_grad):
        return outer * _smoothstep5((r_norm - hr) / w_tr), r_max_ratio
    return outer, r_max_ratio


def _oblate_coords(r2: torch.Tensor, z: torch.Tensor, inv_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """NaN-free oblate spheroidal coordinates (mu, zeta) for Conway (1995) modes.

    Uses signed-branch |z| = z * sign(z >= 0) and explicit cancellation-free
    branches so forward values and autograd derivatives remain finite and exact
    on the axis r = 0, disk plane z = 0, slipstream boundary r = a, and rim.
    """
    z_sign = torch.where(z >= 0.0, 1.0, -1.0)
    za = (z * z_sign) * inv_a
    za2 = za * za
    B = r2 + za2 - 1.0
    D = torch.sqrt(B * B + 4.0 * za2 + 1e-30)
    pos = B >= 0.0
    s_dpb = torch.sqrt(torch.where(pos, D + B, torch.ones_like(B)))
    s_dmb = torch.sqrt(torch.where(pos, torch.ones_like(B), D - B))
    mu = torch.where(pos, _INV_SQRT2 * s_dpb, _SQRT2 * za / s_dmb)
    ze = torch.where(pos, _SQRT2 * za / s_dpb, _INV_SQRT2 * s_dmb)
    return mu, ze


def _horner_pair(t: torch.Tensor, cq: tuple[float, ...], cd: tuple[float, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    sq = t * cq[-1] + cq[-2]
    sd = t * cd[-1] + cd[-2]
    for j in range(len(cq) - 3, -1, -1):
        sq = sq * t + cq[j]
        sd = sd * t + cd[j]
    return sq, sd


def _oblate_qd_13(mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalized Legendre functions (q1h, q3h) and derivatives (d1h, d3h)."""
    large = mu > 5.0
    mu_s = torch.where(large, torch.ones_like(mu), mu)
    f = torch.atan2(torch.ones_like(mu_s), mu_s)
    m2 = mu_s * mu_s
    q1h = 1.0 - mu_s * f
    q2 = 0.5 * ((3.0 * m2 + 1.0) * f - 3.0 * mu_s)
    q3 = (2.0 / 3.0) + 2.5 * m2 - 0.5 * mu_s * (5.0 * m2 + 3.0) * f
    q3h = 1.5 * q3
    d1h = mu_s * q1h - f
    d3h = 4.5 * (mu_s * q3 - q2)
    if bool(large.any()):
        ml = mu[large]
        inv_m = 1.0 / ml
        t = inv_m * inv_m
        sq1, sd1 = _horner_pair(t, _C_Q1, _C_D1)
        sq3, sd3 = _horner_pair(t, _C_Q3, _C_D3)
        q1h = q1h.masked_scatter(large, t * sq1)
        d1h = d1h.masked_scatter(large, -(1.0 + t) * inv_m * sd1)
        q3h = q3h.masked_scatter(large, (t * t) * sq3)
        d3h = d3h.masked_scatter(large, -(1.0 + t) * (t * inv_m) * sd3)
    return q1h, q3h, d1h, d3h


def _oblate_qd_135(mu: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Normalized Legendre functions (q1h, q3h, q5h) and derivatives (d1h, d3h, d5h)."""
    large = mu > 5.0
    mu_s = torch.where(large, torch.ones_like(mu), mu)
    f = torch.atan2(torch.ones_like(mu_s), mu_s)
    m2 = mu_s * mu_s
    q1h = 1.0 - mu_s * f
    q2 = 0.5 * ((3.0 * m2 + 1.0) * f - 3.0 * mu_s)
    q3 = (2.0 / 3.0) + 2.5 * m2 - 0.5 * mu_s * (5.0 * m2 + 3.0) * f
    q4 = 0.125 * ((35.0 * m2 * m2 + 30.0 * m2 + 3.0) * f - 35.0 * mu_s * m2 - (55.0 / 3.0) * mu_s)
    q5 = (-9.0 * mu_s * q4 + 4.0 * q3) / 5.0
    q3h = 1.5 * q3
    q5h = (15.0 / 8.0) * q5
    d1h = mu_s * q1h - f
    d3h = 4.5 * (mu_s * q3 - q2)
    d5h = (75.0 / 8.0) * (mu_s * q5 - q4)
    if bool(large.any()):
        ml = mu[large]
        inv_m = 1.0 / ml
        t = inv_m * inv_m
        t2 = t * t
        sq1, sd1 = _horner_pair(t, _C_Q1, _C_D1)
        sq3, sd3 = _horner_pair(t, _C_Q3, _C_D3)
        sq5, sd5 = _horner_pair(t, _C_Q5, _C_D5)
        q1h = q1h.masked_scatter(large, t * sq1)
        d1h = d1h.masked_scatter(large, -(1.0 + t) * inv_m * sd1)
        q3h = q3h.masked_scatter(large, t2 * sq3)
        d3h = d3h.masked_scatter(large, -(1.0 + t) * (t * inv_m) * sd3)
        q5h = q5h.masked_scatter(large, (t2 * t) * sq5)
        d5h = d5h.masked_scatter(large, -(1.0 + t) * (t2 * inv_m) * sd5)
    return q1h, q3h, q5h, d1h, d3h, d5h


def _conway_basis_spec(loading: str, hub_ratio: torch.Tensor, edge_smoothing: float,
                       device) -> dict:
    """Return dimensionless Conway (1995) basis representation and radial moments.

    - ``conway_elliptic`` with ``hub_ratio == 0`` (non-differentiated hub) uses
      the exact single-radius closed-form mode ``w(r) = (r/R)^2 (1-(r/R)^2)^(3/2)
      = g_2(r; R) - g_3(r; R)`` with exact analytic radial integrals.
    - ``conway_elliptic`` with ``hub_ratio > 0`` and ``uniform`` represent the
      smooth radial profile as a finite superposition ``sum_j beta_j g_2(r; alpha_j R)``
      of exact C^1 Conway (1995) half-integer modes.
    """
    hr_grad = bool(hub_ratio.requires_grad)
    hr_val = float(hub_ratio.detach())
    if loading == "conway_elliptic" and hr_val <= 0.0 and not hr_grad:
        key = ("single_g23", 0.0, 0.0, str(torch.device(device)))
        cached = _CONWAY_BASIS_CACHE.get(key)
        if cached is not None:
            return cached
        gl_x, gl_w = _gauss_legendre_unit(64, device)
        r_q = gl_x
        w_q = (r_q * r_q) * torch.clamp(1.0 - r_q * r_q, min=0.0) ** 1.5
        spec = dict(
            mode="single_g23",
            alphas=None,
            betas=None,
            r_max_ratio=1.0,
            I_1=torch.tensor(4.0 / 35.0, dtype=DTYPE, device=device),
            I_2=torch.tensor(1.0 / 60.0, dtype=DTYPE, device=device),
            r_q=r_q,
            dr_q=gl_w,
            w_q=w_q,
        )
        _CONWAY_BASIS_CACHE[key] = spec
        return spec

    cache_key = None if hr_grad else (loading, round(hr_val, 8), round(float(edge_smoothing), 8), str(torch.device(device)))
    if cache_key is not None:
        cached = _CONWAY_BASIS_CACHE.get(cache_key)
        if cached is not None:
            return cached

    hr = hub_ratio.to(device=device, dtype=DTYPE)
    if loading == "conway_elliptic":
        r_max_ratio = 1.0
        m_in = min(7, max(4, int(round(16.0 * hr_val)))) if hr_val > 0.0 else 0
        m_out = 18 - m_in
        if m_in > 0:
            u_in = 0.5 * (1.0 - torch.cos(
                math.pi * torch.arange(1, m_in + 1, dtype=DTYPE, device=device) / (m_in + 1)
            ))
            u_out = 0.5 * (1.0 - torch.cos(
                math.pi * torch.arange(0, m_out, dtype=DTYPE, device=device) / max(m_out - 1, 1)
            ))
            alphas = torch.cat((hr * u_in, hr + (1.0 - hr) * u_out))
        else:
            u = 0.5 * (1.0 - torch.cos(
                math.pi * torch.arange(1, 19, dtype=DTYPE, device=device) / 18.0
            ))
            alphas = 0.05 + 0.95 * u
        r_grid = torch.linspace(0.0, 1.0, 400, dtype=DTYPE, device=device)
        y, r_max_ratio = _radial_target_unit(r_grid, loading, hr, hr_val, edge_smoothing)
        wt = torch.where(r_grid <= hr, torch.full_like(r_grid, 4.0), torch.ones_like(r_grid)) if hr_val > 0.0 else torch.ones_like(r_grid)
    else:
        w_tr = min(4.0 * float(edge_smoothing), 0.45 * max(1.0 - hr_val, 0.05))
        r_max_ratio = 1.0 + 0.5 * w_tr
        outer_start = r_max_ratio - w_tr
        parts = []
        if hr_val > 0.0:
            parts.append(hr * torch.linspace(0.25, 0.75, 3, dtype=DTYPE, device=device))
            parts.append(hr + w_tr * torch.linspace(0.0, 1.0, 7, dtype=DTYPE, device=device))
            if hr_val + w_tr < outer_start - 1e-4:
                t_mid = torch.linspace(0.25, 0.75, 3, dtype=DTYPE, device=device)
                parts.append((hr + w_tr) + t_mid * (outer_start - (hr + w_tr)))
        else:
            parts.append(torch.linspace(0.15, outer_start, 8, dtype=DTYPE, device=device)[:-1])
        parts.append(torch.linspace(outer_start, r_max_ratio, 9, dtype=DTYPE, device=device))
        alphas = torch.cat(parts)
        r_grid_parts = [
            torch.linspace(0.0, r_max_ratio, 350, dtype=DTYPE, device=device),
            torch.linspace(outer_start - 0.2 * w_tr, r_max_ratio, 100, dtype=DTYPE, device=device),
        ]
        if hr_val > 0.0:
            r_grid_parts.append(
                torch.clamp(hr + w_tr * torch.linspace(-0.2, 1.2, 100, dtype=DTYPE, device=device),
                            min=0.0, max=r_max_ratio)
            )
        r_grid = torch.cat(r_grid_parts)
        y, r_max_ratio = _radial_target_unit(r_grid, loading, hr, hr_val, edge_smoothing)
        wt = torch.where(r_grid <= hr, torch.full_like(r_grid, 4.0), torch.ones_like(r_grid)) if hr_val > 0.0 else torch.ones_like(r_grid)

    ratio2 = (r_grid[:, None] / alphas[None, :]) ** 2
    inside = ratio2 < 1.0
    omr2 = torch.where(inside, 1.0 - ratio2, torch.ones_like(ratio2))
    A = torch.where(inside, omr2 * torch.sqrt(omr2), torch.zeros_like(ratio2))
    Aw = A * wt[:, None]
    yw = y * wt
    M = int(alphas.shape[0])
    reg = 1e-10 * torch.eye(M, dtype=DTYPE, device=device)
    betas = torch.linalg.solve(Aw.T @ Aw + reg, Aw.T @ yw)

    # 64-pt Gauss-Legendre radial integrals on [0, r_max_ratio] using the smooth
    # C^2 target envelope for exact thrust & torque conservation.
    gl_x, gl_w = _gauss_legendre_unit(64, device)
    r_q = gl_x * r_max_ratio
    dr_q = gl_w * r_max_ratio
    w_q, _ = _radial_target_unit(r_q, loading, hr, hr_val, edge_smoothing)
    # Dimensionless area averages (normalized by pi * R^2): int_0^{r_max} 2 r w(r) dr.
    I_1 = torch.clamp((2.0 * r_q * w_q * dr_q).sum(), min=1e-30)
    I_2 = torch.clamp((2.0 * r_q * w_q * w_q * dr_q).sum(), min=1e-30)

    spec = dict(
        mode="superposition_g2",
        alphas=alphas,
        betas=betas,
        r_max_ratio=r_max_ratio,
        I_1=I_1,
        I_2=I_2,
        r_q=r_q,
        dr_q=dr_q,
        w_q=w_q,
    )
    if cache_key is not None:
        _CONWAY_BASIS_CACHE[cache_key] = spec
    return spec


def _eval_conway_single_g23(d_perp: torch.Tensor, z: torch.Tensor,
                            radius: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact closed-form Conway (1995) single-radius mode w(r) = (r/R)^2 (1-(r/R)^2)^(3/2)."""
    inv_a = 1.0 / radius
    r2_raw = (d_perp * d_perp).sum(dim=-1)
    r2 = r2_raw * (inv_a * inv_a)
    mu, ze = _oblate_coords(r2, z, inv_a)
    mu2 = mu * mu
    ze2 = ze * ze
    q1h, q3h, q5h, d1h, d3h, d5h = _oblate_qd_135(mu)

    # w(r) = g_2(r; R) - g_3(r; R) -> Legendre weights (a1, a3, a5) = (6/35, -2/45, -8/63).
    a1 = 6.0 / 35.0
    a3 = -2.0 / 45.0
    a5 = -8.0 / 63.0
    P3_over_z = 0.5 * (5.0 * ze2 - 3.0)
    P5_over_z = 0.125 * (63.0 * ze2 * ze2 - 70.0 * ze2 + 15.0)
    vz_h = ze * (a1 * q1h + a3 * P3_over_z * q3h + a5 * P5_over_z * q5h)

    Pp3 = 1.5 * (5.0 * ze2 - 1.0)
    Pp5 = (15.0 / 8.0) * (21.0 * ze2 * ze2 - 14.0 * ze2 + 1.0)
    vr_fac = ((0.5 * a1 * d1h + (a3 / 12.0) * Pp3 * d3h + (a5 / 30.0) * Pp5 * d5h)
              / (1.0 + mu2)) * inv_a

    inside = r2 < 1.0
    omr2 = torch.where(inside, 1.0 - r2, torch.ones_like(r2))
    w_disk = torch.where(inside, r2 * omr2 * torch.sqrt(omr2), torch.zeros_like(r2))
    vz = torch.where(z >= 0.0, 2.0 * w_disk - vz_h, vz_h)
    v_perp = vr_fac.unsqueeze(-1) * d_perp
    return vz, v_perp, w_disk


def _eval_conway_g2_superposition(d_perp: torch.Tensor, z: torch.Tensor,
                                  radii: torch.Tensor,
                                  betas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact closed-form Conway (1995) batched superposition sum_j beta_j g_2(r, z; a_j)."""
    inv_a = 1.0 / radii[None, :]
    r2_raw = (d_perp * d_perp).sum(dim=-1, keepdim=True)
    r2 = r2_raw * (inv_a * inv_a)
    mu, ze = _oblate_coords(r2, z[:, None], inv_a)
    mu2 = mu * mu
    ze2 = ze * ze
    q1h, q3h, d1h, d3h = _oblate_qd_13(mu)

    vz_h = ze * (0.6 * q1h + 0.2 * (5.0 * ze2 - 3.0) * q3h)
    inside = r2 < 1.0
    omr2 = torch.where(inside, 1.0 - r2, torch.ones_like(r2))
    w_disk_m = torch.where(inside, omr2 * torch.sqrt(omr2), torch.zeros_like(r2))
    vz_m = torch.where(z[:, None] >= 0.0, 2.0 * w_disk_m - vz_h, vz_h)
    vz = vz_m @ betas
    w_disk = w_disk_m @ betas
    vr_fac = (((0.3 * d1h + 0.05 * (5.0 * ze2 - 1.0) * d3h) / (1.0 + mu2)) * inv_a) @ betas
    v_perp = vr_fac[:, None] * d_perp
    return vz, v_perp, w_disk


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
    u_a_in = (u_in_vec * axis).sum()
    if not bool(torch.isfinite(u_a_in) & (u_a_in >= 0)):
        raise ValueError("Actuator disk requires finite, nonnegative axial inflow")
    u_perp_in = u_in_vec - u_a_in * axis

    J_nom = (ov["J"].to(device=device, dtype=DTYPE) if "J" in ov
             else (None if disk.J is None else torch.tensor(disk.J, dtype=DTYPE, device=device)))
    # J_nom = V_inf/(nD); velocities are in units of V_inf. Dividing by
    # cos(incidence) here would cancel the effect of a tilted disk.
    J_eff = None if J_nom is None else J_nom * u_a_in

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

    # Exact Conway (1995) radial basis & disk-plane thrust/torque normalization.
    # Disk Bernoulli total-pressure jump: dCp0(r) = 4 * w_a(r) * (u_a_in + w_a(r))
    # Thrust conservation: (1/2) int dCp0 dA = (1/2) * Tc * A_disk
    #   <=> 4 * I_1 * u_a_in * c_w + 4 * I_2 * c_w^2 = Tc.
    hub_ratio = hub_radius / radius
    basis = _conway_basis_spec(disk.loading, hub_ratio, disk.edge_smoothing, device)
    I_1 = basis["I_1"]
    I_2 = basis["I_2"]
    disc = torch.clamp((I_1 * u_a_in) ** 2 + I_2 * Tc, min=0.04 * (I_1 * u_a_in) ** 2)
    c_w = Tc / (2.0 * (I_1 * u_a_in + torch.sqrt(disc)).clamp_min(1e-30))

    area_disk = math.pi * radius * radius
    area_ann = torch.clamp(math.pi * (radius * radius - hub_radius * hub_radius), min=1e-30)
    w_a_mean = (c_w * I_1) * (area_disk / area_ann)

    # Disk-plane angular momentum conservation for swirl normalization:
    #   Q* = int r * (u_a_in + w_a(r)) * v_th(r) * 2*pi*r dr = 0.5 * Qc * A_disk * R.
    r_q = basis["r_q"] * radius
    dr_q = basis["dr_q"] * radius
    w_unit_q = basis["w_q"]
    w_a_q = c_w * w_unit_q
    r_core = 0.05 * radius
    v_th_base_q = w_unit_q * r_q / (r_q * r_q + r_core * r_core)
    I_Q = torch.clamp((2.0 * math.pi * r_q * r_q * (u_a_in + w_a_q) * v_th_base_q * dr_q).sum(), min=1e-30)
    Q_star = 0.5 * Qc * area_disk * radius
    c_Q = Q_star / I_Q

    return dict(
        center=center, axis=axis, diameter=diameter, radius=radius,
        hub_diameter=hub_diameter, hub_radius=hub_radius,
        delta_r=delta_r, delta_x=delta_x, area_disk=area_disk,
        u_in_vec=u_in_vec, u_a_in=u_a_in, u_perp_in=u_perp_in,
        J_nom=J_nom, J_eff=J_eff, CT_eff=CT_eff, CP_eff=CP_eff,
        Tc=Tc, Qc=Qc, c_w=c_w, c_Q=c_Q, w_a_mean=w_a_mean,
        r_core=r_core, Q_star=Q_star, basis=basis,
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
        delta_x = op["delta_x"]
        u_a_in = op["u_a_in"]
        c_w = op["c_w"]
        basis = op["basis"]

        lead_shape = pts.shape[:-1]
        rel = (pts - center).reshape(-1, 3)
        x_a = (rel * axis).sum(dim=-1)
        d_perp = rel - x_a.unsqueeze(-1) * axis

        # Exact closed-form Conway (1995) axial + radial induction (strictly solenoidal
        # everywhere in R^3, strictly irrotational outside the slipstream).
        r2_raw = (d_perp * d_perp).sum(dim=-1)
        if basis["mode"] == "single_g23":
            vz_u, vp_u, w_unit_pos = _eval_conway_single_g23(d_perp, x_a, radius)
        else:
            radii_phys = basis["alphas"] * radius
            vz_u, vp_u, _ = _eval_conway_g2_superposition(d_perp, x_a, radii_phys, basis["betas"])
            r_norm = torch.sqrt(r2_raw + (1e-12 * radius) ** 2) / radius
            hub_ratio = op["hub_radius"] / radius
            w_unit_pos, _ = _radial_target_unit(
                r_norm, disk.loading, hub_ratio, float(hub_ratio.detach()), disk.edge_smoothing,
            )

        v_a = c_w * vz_u
        v_perp = c_w * vp_u
        w_signed = c_w * w_unit_pos
        dcp0_disk = 4.0 * w_signed * (u_a_in + w_signed)

        # Smooth downstream axial step H(x_a) for swirl & Bernoulli total-pressure jump.
        h_x = _sigmoid_tanh(x_a / delta_x)
        v_disk_flat = v_a.unsqueeze(-1) * axis + v_perp
        if disk.swirl:
            r_core = op["r_core"]
            swirl_fac = float(disk.spin) * h_x * op["c_Q"] * w_unit_pos / (r2_raw + r_core * r_core)
            v_disk_flat = v_disk_flat + swirl_fac.unsqueeze(-1) * torch.linalg.cross(axis.expand_as(d_perp), d_perp)
        vel = vel + v_disk_flat.reshape(*lead_shape, 3)
        dcp0 = dcp0 + (h_x * dcp0_disk).reshape(lead_shape)

    return vel, dcp0


def disk_wall_field(disks, triangles, freestream, **kwargs):
    """Project slipstream and total pressure onto constant wall-face fields.

    Four equal subdivisions per edge give 16 equal-area microtriangles.
    Their centroid rule is invariant to vertex permutations, including mirrors.
    Only quadrature changes, never the geometry or the wall unknown count.
    """
    bary = triangles.new_tensor([
        (i + a, j + a, 4 - i - j - 2*a)
        for n, a in ((4, 1/3), (3, 2/3))
        for i in range(n) for j in range(n-i)
    ]) / 4
    fields = []
    for block in triangles.split(512):
        points = torch.einsum("qk,fkj->fqj", bary, block)
        velocity, jump = evaluate_disk_field(disks, points, freestream, **kwargs)
        fields.append((velocity.mean(1), jump.mean(1)))
    return torch.cat([v for v, _ in fields]), torch.cat([dp for _, dp in fields])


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


def _wake_velocity_rows(tri, points, stencil, step):
    """Differentiate on each side separately; a potential jump is not velocity."""
    from .p1_assembly_torch import _doublet_block

    normal = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal = normal / torch.linalg.vector_norm(normal, dim=1, keepdim=True)
    delta = points[:, None] - tri[None, :, 0]
    height = (delta * normal).sum(-1, keepdim=True)
    # Keep every +/- step probe on its own side. Inside this thin band
    # interpolate the velocities, giving the mean trace on the sheet itself.
    band = 2 * step
    def trace(h):
        center = points[:, None] + (h - height) * normal
        x = center[:, None, None] + stencil[None, :, :, None, :]
        rows = _doublet_block(tri, x.flatten(0, 2), None, check=False)
        rows = rows.reshape(len(points), 3, 2, len(tri), 3)
        return (rows[:, :, 1] - rows[:, :, 0]) / (2 * step)

    side = torch.where(height >= 0, 1., -1.)
    near = trace(side * height.abs().clamp_min(band))
    weight = (0.5 - height.abs() / (2 * band)).clamp_min(0.)
    far = trace(-side * band)
    return torch.lerp(near, far, weight[:, None])


def _probe_operators(mesh, pts, step_fraction, include_wake, with_source, weights=None):
    """Linear maps from wall, source and wake strengths to exterior velocity.

    For fixed disk feedback, reduce the probes to one vector per disk before
    retaining the maps. No geometry work is repeated between coupling steps.
    """
    from .p1_assembly_torch import _doublet_block

    dev = pts.device
    step = float(step_fraction) * float(mesh.numerical_chord)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Expected positive exterior probe step")
    stencil = torch.eye(3, dtype=DTYPE, device=dev)[:, None] * pts.new_tensor([-step, step])[:, None]
    n = len(pts) if weights is None else len(weights)
    wall = pts.new_zeros(n, 3, mesh.ndof_mu)
    source = pts.new_zeros(n, 3, len(mesh.faces)) if with_source else None
    wake = []
    tris = torch.as_tensor(mesh.xyz, dtype=DTYPE, device=dev)[torch.as_tensor(mesh.faces, dtype=torch.long, device=dev)]
    dofs = torch.as_tensor(mesh.dof_face, dtype=torch.long, device=dev)
    x = (pts[:, None, None] + stencil).reshape(-1, 3)
    chunk = 128 if dev.type == "cuda" else 64

    def reduce(rows):
        if weights is None:
            return rows
        return (weights @ rows.flatten(1)).reshape(n, *rows.shape[1:])

    def gradient(rows):
        r = rows.reshape(len(pts), 3, 2, -1)
        return reduce((r[:, :, 1] - r[:, :, 0]) / (2 * step))

    for start in range(0, len(tris), chunk):
        sl = slice(start, start + chunk)
        rows = _doublet_block(tris[sl], x, None, check=False)
        wall.index_add_(2, dofs[sl].reshape(-1), gradient(rows))
        if with_source:
            source[:, :, sl] = gradient(_single_layer_block(tris[sl], x, None))
    if include_wake:
        for group in mesh.groups:
            xyz = torch.as_tensor(group.wake_xyz, dtype=DTYPE, device=dev)
            faces = torch.as_tensor(group.wake_faces, dtype=torch.long, device=dev)
            nodal = pts.new_zeros(n, 3, len(xyz))
            for start in range(0, len(faces), chunk):
                f = faces[start:start + chunk]
                rows = _wake_velocity_rows(xyz[f], pts, stencil, step)
                nodal.index_add_(2, f.reshape(-1), reduce(rows.flatten(2)))
            wake.append(nodal @ torch.as_tensor(group.gamma_hat, dtype=DTYPE, device=dev))
    return wall, source, torch.cat(wake, dim=2) if wake else None


def _probe_velocity(operators, mu, gamma, sigma_disk):
    wall, source, wake = operators
    def vector(values):
        return torch.as_tensor(values, dtype=wall.dtype, device=wall.device).reshape(-1)
    v = wall @ vector(mu)
    if source is not None:
        v = v + source @ vector(sigma_disk)
    if wake is not None:
        v = v + wake @ vector(gamma)
    return v


def exterior_perturbation_velocity(mesh, mu: torch.Tensor, gamma: torch.Tensor,
                                   points: torch.Tensor, *,
                                   sigma_disk: torch.Tensor | None = None,
                                   step_fraction: float = 1e-4,
                                   device=None,
                                   include_wake: bool = True) -> torch.Tensor:
    """Exterior perturbation velocity with mean velocity traces on wake sheets."""
    pts = torch.as_tensor(points, dtype=DTYPE, device=device).reshape(-1, 3)
    if not len(pts):
        return pts.new_zeros((0, 3))
    return torch.cat([
        _probe_velocity(_probe_operators(mesh, block, step_fraction, include_wake,
                                         sigma_disk is not None), mu, gamma, sigma_disk)
        for block in pts.split(64)
    ])


def compute_two_way_inflows(mesh, disks: Sequence[ActuatorDisk], mu: torch.Tensor,
                            gamma: torch.Tensor, freestream: torch.Tensor, *,
                            symmetry: bool = False,
                            current_inflows: Sequence[torch.Tensor | None] | None = None,
                            sigma_disk: torch.Tensor | None = None,
                            n_radial: int = 4, n_theta: int = 8,
                            _fixed_maps=None,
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
    for phys_idx, (disk, is_mirror, parent_idx) in enumerate(expanded):
        if disk.coupling != "two_way":
            inflows_out[phys_idx] = U
            continue
        if symmetry and is_mirror:
            continue
        pts, wts = disk_quadrature_points(disk, n_radial=n_radial, n_theta=n_theta, device=dev)
        probe_meta.append((phys_idx, parent_idx, pts, wts))

    if probe_meta:
        with torch.no_grad():
            maps = [] if _fixed_maps is None else _fixed_maps
            if not maps:
                for _, _, pts, wts in probe_meta:
                    maps.append(_probe_operators(mesh, pts, 1e-4, True, sigma_disk is not None,
                                                 weights=wts[None]))
            v_bw = torch.cat([_probe_velocity(op, mu, gamma, sigma_disk) for op in maps])
        for v_mean, (phys_idx, parent_idx, pts, wts) in zip(v_bw, probe_meta):
            # Add mutual induction from all OTHER physical disks (excluding self).
            if len(expanded) > 1:
                with torch.no_grad():
                    v_other, _ = evaluate_disk_field(
                        disks, pts, U, symmetry=symmetry,
                        inflows=current_inflows,
                        exclude_physical_index=phys_idx,
                    )
                v_mean = v_mean + wts @ v_other
            u_avg = U + v_mean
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
        v_wall, _ = disk_wall_field(disk_tuple, tris, U, symmetry=symmetry, inflows=inflows)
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


