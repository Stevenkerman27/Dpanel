"""Four high-information research checks, not a gate-heavy validation suite."""
import json
import numpy as np
import pytest
from pathlib import Path
from panel.p1_lifting_g1 import _interpolation_basis,make_wing,from_dpanel_half_surface,solve,alpha_sensitivity


def test_interpolation_basis_uses_one_bracket_near_tightly_spaced_stations():
    stations = np.array([-1.5, -1.49985, 0., 1.49985, 1.5])
    values = np.array([-1.5-1e-13, -1.49985-1e-13, 1.49985+1e-13, 1.5+1e-13])
    basis = _interpolation_basis(values, stations)
    np.testing.assert_allclose(basis.sum(axis=1), 1., atol=1e-15, rtol=0.)
    np.testing.assert_allclose(basis @ stations, np.clip(values, -1.5, 1.5),
                               atol=1e-15, rtol=0.)
    np.testing.assert_array_equal(np.count_nonzero(basis, axis=1), [1, 2, 2, 1])
    with pytest.raises(ValueError, match="Stations do not cover"):
        _interpolation_basis([1.5+1e-8], stations)


def test_default_wake_length_is_ten_chords():
    wing=make_wing(chord=2.)
    assert np.ptp(wing.wake_xyz[:,0]) == 20.


def test_g1_picks_circulation_at_nonzero_incidence_without_hardcoded_cl():
    wing=make_wing(chord_panels=4,span_panels=4,wake_panels=2)
    zero=solve(wing,0.,kutta='pressure')
    positive=solve(wing,5.,kutta='pressure')
    assert abs(zero['CL'])<1e-3 and abs(zero['CL_gamma'])<1e-3
    assert positive['CL']>.15 and positive['CL_gamma']>.15
    assert positive['jump_rms']<1e-10
    assert positive['pressure_kutta_rms']<2e-4


def test_linear_and_nonlinear_kutta_are_separate_closures():
    wing=make_wing(chord_panels=4,span_panels=6)
    a=solve(wing,5.,kutta='signed_speed')
    b=solve(wing,5.,kutta='pressure')
    assert a['CL']>.2 and b['CL']>.2
    assert abs(a['CL']-b['CL'])<.02
    assert a['signed_kutta_rms']<1e-10
    assert b['pressure_kutta_rms']<1e-4
    assert a['jump_rms']<1e-10 and b['jump_rms']<1e-10


def test_alpha_derivative_is_analytic_not_finite_difference_fit():
    wing=make_wing(chord_panels=4,span_panels=4)
    result=alpha_sensitivity(wing,5.)
    h=1e-3
    derivative=(solve(wing,5.+h,kutta='signed_speed')['CL']-solve(wing,5.-h,kutta='signed_speed')['CL'])/(2*np.deg2rad(h))
    assert abs(result['dCL_dalpha_rad']-derivative)<2e-7


def test_half_surface_adapter_runs_full_mirrored_g1(tmp_path):
    w=make_wing(chord_panels=4,span_panels=4,wake_panels=2)
    xyz=np.vstack([w.xyz,w.wake_xyz]);wake=w.wake_faces+len(w.xyz)
    wall_half=w.faces[w.xyz[w.faces][:,:,1].mean(axis=1)>1e-9]
    wake_half=wake[xyz[wake][:,:,1].mean(axis=1)>1e-9]
    used=np.unique(np.r_[wall_half.ravel(),wake_half.ravel(),w.te_geo[2:]])
    ind={int(v):k for k,v in enumerate(used)}
    def map_indices(a):return np.vectorize(ind.__getitem__)(a).tolist()
    te=np.stack((w.te_geo[2:],w.te_geo[2:]),axis=1)
    fixture=dict(coordinates=xyz[used].tolist(),faces=map_indices(wall_half),
                 wake_faces=map_indices(wake_half),trailing_edges=map_indices(te),
                 gamma_stations=w.gamma_y[2:].tolist(),reference_chord=w.chord,
                 reference_area=w.reference_area,reference_point=[0,0,0])
    p=tmp_path/'half_surface.json';p.write_text(json.dumps(fixture))
    full=from_dpanel_half_surface(p)
    result=solve(full,5.,kutta='pressure')
    assert len(full.faces)==len(w.faces)
    assert full.ndof_mu==w.ndof_mu
    assert result['CL']>.15 and result['CL_gamma']>.15
    assert result['jump_rms']<1e-10


@pytest.mark.parametrize('nc,ns,camber', [
    (3, 3, 0.0),
    (4, 5, 0.04),
    (6, 6, 0.0),
    (8, 6, 0.08),
    (20, 4, 0.02),
])
def test_make_wing_strip_caps_and_symmetric_diagonals(nc, ns, camber):
    from panel.p1_filament_free_wake import structured_wake
    from panel.p1_lifting_g2 import combine_wings
    from panel.p1_symmetry import mirror_faces, mirror_indices, symmetry_maps

    wing = make_wing(chord_panels=nc, span_panels=ns, camber=camber, wake_panels=2)
    # Perimeter rings plus two interior camber-line midrows (one per tip cap).
    assert len(wing.xyz) == 2 * nc * (ns + 1) + 2 * (nc - 1)
    assert len(wing.faces) == 4 * nc * ns + 8 * (nc - 1)
    cap_mask = wing.face_bank == 0
    assert int(cap_mask.sum()) == 8 * (nc - 1)

    # Watertight oriented closed manifold: every directed half-edge has a unique opposite.
    edges = np.concatenate((wing.faces[:, [0, 1]], wing.faces[:, [1, 2]], wing.faces[:, [2, 0]]))
    edge_set = {(int(u), int(v)) for u, v in edges}
    assert len(edge_set) == len(edges)
    assert all((v, u) in edge_set for u, v in edge_set)

    # Strictly positive areas and outward normals on wing banks and both tip caps.
    tri = wing.xyz[wing.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.all(np.linalg.norm(normals, axis=1) > 0.)
    assert np.all(normals[wing.face_bank == 1, 2] > 0.)
    assert np.all(normals[wing.face_bank == -1, 2] < 0.)
    cap_y = tri[cap_mask, :, 1].mean(axis=1)
    assert np.all(normals[cap_mask][cap_y > 0, 1] > 0.)
    assert np.all(normals[cap_mask][cap_y < 0, 1] < 0.)
    assert np.allclose(normals[cap_mask][:, [0, 2]], 0., atol=1e-14)

    # Wake matches structured_wake contract; full y=0 mirror symmetry when ns is even.
    model = combine_wings([wing])
    structured_wake(model.groups[0])

    if ns % 2 == 0:
        w_partner = mirror_indices(wing.wake_xyz, 1e-12)
        w_set = {frozenset(int(v) for v in f) for f in wing.wake_faces}
        assert {frozenset(int(w_partner[v]) for v in f) for f in wing.wake_faces} == w_set
        # Native y=0 mirror symmetry without calling mirror_faces first.
        symmetry_maps(model)
        mirrored = mirror_faces(wing.xyz, wing.faces)
        orig_set = {frozenset(int(v) for v in f) for f in wing.faces}
        mir_set = {frozenset(int(v) for v in f) for f in mirrored}
        assert orig_set == mir_set

    if camber == 0.0:
        # Exact z=0 mirror symmetry across wing banks and both two-row tip caps,
        # preserving vertex index 1 (the Duffy quadrature pole) on reversed twins.
        from scipy.spatial import cKDTree
        z_dist, z_partner = cKDTree(wing.xyz).query(wing.xyz * [1., 1., -1.])
        assert float(z_dist.max()) < 1e-14
        face_tuples = {tuple(int(v) for v in f) for f in wing.faces}
        assert all((int(z_partner[c]), int(z_partner[b]), int(z_partner[a])) in face_tuples
                   for a, b, c in wing.faces)
        if nc == 6 and ns == 6:
            assert abs(solve(wing, 0., kutta='pressure')['CL']) < 1e-12

    if nc == 20:
        # Strip cap avoids the skinny tip-cap triangles of the legacy 0.42c centroid fan.
        def min_quality(pts_tri):
            u = pts_tri[:, 1] - pts_tri[:, 0]
            v = pts_tri[:, 2] - pts_tri[:, 0]
            return float(np.min(np.linalg.norm(np.cross(u, v), axis=1) /
                                (u * u + v * v + (u - v) ** 2).sum(axis=1)))
        right_cap = tri[cap_mask & (tri[:, :, 1].mean(axis=1) > 0)]
        # Build legacy 0.42c centroid fan on the same right-tip perimeter for comparison.
        from panel.p1_lifting_g1 import _airfoil
        x = .5 * (1 - np.cos(np.linspace(0, np.pi, nc + 1)))
        t, zc = _airfoil(x, thickness=.12, camber=camber)
        perim = np.vstack([
            np.column_stack((x, np.full_like(x, 2.), zc + t)),
            np.column_stack((x[-2:0:-1], np.full(nc - 1, 2.), zc[-2:0:-1] - t[-2:0:-1])),
        ])
        ctr = np.array([.42, 2., float(np.interp(.42, x, zc))])
        fan = np.stack([perim, np.roll(perim, -1, axis=0), np.broadcast_to(ctr, perim.shape)], axis=1)
        assert min_quality(right_cap) > min_quality(fan)


@pytest.mark.parametrize("nc,ns,taper,cap_panels", [(4, 6, 1.0, 4), (6, 8, 0.5, 6)])
def test_make_wing_round_tip_cap_and_taper(nc, ns, taper, cap_panels):
    from panel.p1_filament_free_wake import structured_wake
    from panel.p1_lifting_g2 import combine_wings, solve_multi
    from panel.p1_symmetry import mirror_faces, symmetry_maps
    from scipy.spatial import cKDTree

    wing = make_wing(
        chord_panels=nc,
        span_panels=ns,
        thickness=0.12,
        camber=0.0,
        span=4.0,
        chord=1.0,
        taper=taper,
        tip_cap="round",
        cap_panels=cap_panels,
    )
    assert wing.reference_area == pytest.approx(4.0 * (1.0 + taper) / 2.0)
    # Rounded tip cap extends beyond nominal half-span by half tip thickness (0.06 * taper).
    assert wing.xyz[:, 1].max() == pytest.approx(2.0 + 0.06 * taper, abs=0.01)

    edges = np.vstack([wing.faces[:, [0, 1]], wing.faces[:, [1, 2]], wing.faces[:, [2, 0]]])
    fwd = {(int(a), int(b)) for a, b in edges}
    assert len(fwd) == len(edges)
    assert all((int(b), int(a)) in fwd for a, b in edges)

    tri = wing.xyz[wing.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.sum(np.einsum("ij,ij->i", tri[:, 0], normals)) / 6.0 > 0.0
    cap_mask = wing.face_bank == 0
    cap_cen = tri[cap_mask].mean(axis=1)
    assert np.all(cap_cen[:, 1] * normals[cap_mask, 1] >= -1e-14)

    model = combine_wings([wing])
    structured_wake(model.groups[0])
    symmetry_maps(model)
    mirrored = mirror_faces(wing.xyz, wing.faces)
    assert {frozenset(int(v) for v in f) for f in wing.faces} == {
        frozenset(int(v) for v in f) for f in mirrored
    }
    z_dist, z_partner = cKDTree(wing.xyz).query(wing.xyz * [1.0, 1.0, -1.0])
    assert float(z_dist.max()) < 1e-14
    face_tuples = {tuple(int(v) for v in f) for f in wing.faces}
    assert all((int(z_partner[c]), int(z_partner[b]), int(z_partner[a])) in face_tuples
               for a, b, c in wing.faces)
    assert abs(solve_multi(model, 0.0, kutta="pressure")["CL"]) < 1e-12
