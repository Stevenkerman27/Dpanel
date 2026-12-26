"""Shared ideal gas and first-layer sizing for both S-A sampling paths."""
import math

# Physical constants for Sutherland ideal-gas freestream state
MU_REF_PAS = 1.716e-5
T_REF_K = 273.15
S_SUTH_K = 110.4
GAMMA_AIR = 1.4
R_GAS_J_KGK = 287.058
DEFAULT_T_INF_K = 288.15  # ISA sea-level static temperature
DEFAULT_TARGET_YPLUS = 1.0
DEFAULT_PRISM_STRETCH = 1.30


def sutherland_viscosity(T_K: float) -> float:
    """Dynamic viscosity [Pa*s] via Sutherland's law for air."""
    T = float(T_K)
    return MU_REF_PAS * ((T / T_REF_K) ** 1.5) * ((T_REF_K + S_SUTH_K) / (T + S_SUTH_K))


def compute_freestream_si(
    mach: float,
    reynolds: float,
    ref_chord_m: float,
    *,
    T_inf_K: float = DEFAULT_T_INF_K,
    target_yplus: float = DEFAULT_TARGET_YPLUS,
    prism_stretch: float = DEFAULT_PRISM_STRETCH,
) -> dict[str, float]:
    """Compute exact SI freestream quantities and prism stack sizing under Sutherland ideal-gas air."""
    M = float(mach)
    Re = float(reynolds)
    c_ref = max(float(ref_chord_m), 1e-6)
    T = float(T_inf_K)
    y_tgt = max(float(target_yplus), 0.5)
    stretch = max(float(prism_stretch), 1.05)

    a_inf = math.sqrt(GAMMA_AIR * R_GAS_J_KGK * T)
    U_inf = M * a_inf
    mu_inf = sutherland_viscosity(T)
    rho_inf = Re * mu_inf / max(U_inf * c_ref, 1e-30)
    P_inf = rho_inf * R_GAS_J_KGK * T
    q_inf = 0.5 * rho_inf * U_inf * U_inf

    # Schlichting turbulent flat-plate skin-friction estimate for prism first-layer sizing
    cf_est = (2.0 * math.log10(max(Re, 1.0e5)) - 0.65) ** (-2.3)
    tau_w = q_inf * cf_est
    u_tau = math.sqrt(tau_w / max(rho_inf, 1e-30))
    # Wall distance to first cell centroid for y+ = 1.0 (kept for physical reference)
    y_plus1_centroid_m = mu_inf / max(rho_inf * u_tau, 1e-30)
    # Wall distance to first cell centroid for target y+ (default y+ = 1.0 wall-resolved sublayer)
    first_layer_y_m_target = y_tgt * y_plus1_centroid_m
    # Full first-prism-layer cell thickness is ~2 * centroid distance
    prism_first_layer_thickness_m = 2.0 * first_layer_y_m_target
    # Boundary-layer thickness estimate (turbulent flat plate delta99 ~ 0.37 c Re^-0.2)
    delta99_est_m = 0.37 * c_ref * (max(Re, 1.0e5) ** -0.2)
    target_total = 1.05 * delta99_est_m
    raw_layers = math.log(
        1.0 + (stretch - 1.0) * target_total / max(prism_first_layer_thickness_m, 1e-12)
    ) / math.log(stretch)
    if y_tgt <= 3.0:
        prism_layers = int(min(28, max(14, round(raw_layers))))
    else:
        prism_layers = int(min(16, max(5, round(raw_layers))))
    prism_total_thickness_m = prism_first_layer_thickness_m * ((stretch ** prism_layers) - 1.0) / (stretch - 1.0)

    return {
        "T_inf_K": T,
        "P_inf_Pa": P_inf,
        "rho_inf": rho_inf,
        "a_inf_mps": a_inf,
        "U_inf_mps": U_inf,
        "mu_inf_Pas": mu_inf,
        "q_inf_Pa": q_inf,
        "cf_est_schlichting": cf_est,
        "target_yplus": y_tgt,
        "first_layer_y_m_for_yplus1": y_plus1_centroid_m,
        "first_layer_y_m_target": first_layer_y_m_target,
        "prism_first_layer_thickness_m": prism_first_layer_thickness_m,
        "prism_stretch": stretch,
        "prism_layers": prism_layers,
        "prism_total_thickness_m": prism_total_thickness_m,
        "delta99_est_m": delta99_est_m,
        "mach_check": U_inf / a_inf,
        "reynolds_check": rho_inf * U_inf * c_ref / mu_inf,
    }
