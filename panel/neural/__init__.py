"""Differentiable physics-AI hybrid aerodynamics modules (DPanel P3)."""

from .aphynity import (
    AphynityAugmentedLagrangian,
    HybridAeroModel,
    surface_h1_norm,
)
from .backbones import (
    AphynityCorrectionNet,
    LocalK3EdgeResidual,
    NoTokenPhysicsSlice,
    PanelSurrogateNet,
    SurfaceOperatorBlock,
    count_parameters,
)
from .exact_bridge import (
    compute_exact_panel_load_gradients,
    differentiable_exact_panel_outlet,
    extract_panel_outlet_from_state,
    solve_exact_panel_outlet,
)
from .features import (
    DerivedPanelFeatures,
    PanelOutlet,
    SurfaceGeometry,
    approximate_streamwise_reynolds,
    build_derived_features,
    build_geometry_features,
    face_connected_components,
    face_neighbors_k3,
    flat_plate_cf_base,
    local_isentropic_mach,
    surface_geometry_from_xyz,
    surface_gradient_k3,
)
from .guards import MahalanobisTrustMonitor, pool_trust_summary, shock_onset_guard
from .sensors import (
    VirtualSensorSuite,
    enforce_load_conservative_projection,
    integrate_surface_loads,
    project_surface_field_conservative,
    project_tangential,
)

__all__ = [
    "AphynityAugmentedLagrangian",
    "AphynityCorrectionNet",
    "DerivedPanelFeatures",
    "HybridAeroModel",
    "LocalK3EdgeResidual",
    "MahalanobisTrustMonitor",
    "NoTokenPhysicsSlice",
    "PanelOutlet",
    "PanelSurrogateNet",
    "SurfaceGeometry",
    "SurfaceOperatorBlock",
    "VirtualSensorSuite",
    "approximate_streamwise_reynolds",
    "build_derived_features",
    "build_geometry_features",
    "compute_exact_panel_load_gradients",
    "count_parameters",
    "differentiable_exact_panel_outlet",
    "enforce_load_conservative_projection",
    "extract_panel_outlet_from_state",
    "face_connected_components",
    "face_neighbors_k3",
    "flat_plate_cf_base",
    "integrate_surface_loads",
    "local_isentropic_mach",
    "pool_trust_summary",
    "project_surface_field_conservative",
    "project_tangential",
    "shock_onset_guard",
    "solve_exact_panel_outlet",
    "surface_geometry_from_xyz",
    "surface_gradient_k3",
    "surface_h1_norm",
]
