"""Symmetric concept exteriors for the automatic-wake solver.

Coordinates are in common reference units (S=4, c=1); +x downstream.
Only half of each wall is triangulated. A loft returning to y=0 yields a
single closed ring without buried caps; a free tip gets a planar cap.
"""
from dataclasses import replace
import numpy as np

from panel.automatic_wake import candidate_mesh
from panel.loft_mesh import MeshConfig, PRESETS, loft, mirror_parts
from .transport_geometry import transport


def _bwb(cfg):
    sections = []
    for y in np.linspace(0., 2., cfg.span+1):
        bulge = np.exp(-(y/.56)**2)
        sections.append((.56*y-.36*bulge, y, .034*y*y, 1.-.30*y+.92*bulge,
                         .105+.13*bulge, 0., 0.))
    return [loft(cfg, sections)]


def _closed_wing(cfg, joined):
    # The aft edge turns into a rounded connector between the two wing tips.
    lower = (0., 0., 0., .85, .12, 0., 0.)
    upper = (1.65 if joined else .44, 0., .91, .65, .12, 180., 0.)
    if joined:
        start = (.97, 1.86, .31, .5, .11, 0., 0.)
        end = (1.10, 1.86, .61, .5, .11, 180., 0.)
    else:
        start = (.29, 1.86, .0, .56, .11, 0., 0.)
        end = (.55, 1.86, .91, .56, .11, 180., 0.)
    sections = list(np.linspace(lower, start, cfg.span+1))
    for s in np.linspace(.20, .80, max(3, round(cfg.span*(.18 if joined else .42)))):
        x, _, z, c, *_ = (1-s)*np.array(start)+s*np.array(end)
        sections.append((x, 2., z, c, .24, 90., 1.))
    sections.extend(np.linspace(end, upper, cfg.span+1))
    return [loft(cfg, sections)]


def _main(cfg):
    s = cfg.spanwise([0., 1.], [1.2, .46])[:, None]
    return loft(cfg, np.array([0., 0., 0., 1.2, .13, 0., 0.])+s*[.6, 2., 0., -.74, -.03, 0., 0.])


def _twin_tail(cfg):
    # Horizontal stabilizer and both fins are one folded lifting surface.
    sections = list(np.linspace((1.99, 0., .30, .56, .12, 0., 0.),
                                (2.13, .81, .30, .40, .10, 0., 0.), max(4, cfg.span//2)+1))
    sections.append((2.16, .89, .33, .40, .10, 45., 0.))
    sections.extend(np.linspace((2.19, .92, .41, .40, .10, 90., 0.),
                                (2.42, .92, .99, .23, .10, 90., 0.), max(4, cfg.span//2)+1))
    return [_main(cfg), loft(cfg, sections)]


def _downstream_body(cfg, height=.28):
    # The lower surface clears the undeformed wake by 0.08. Reducing height
    # below 0.2 gives a contact case requiring a conforming wake cut.
    body = [(2.-.48*np.cos(t), .23*np.sin(t), height, .96*np.cos(t), .40/.96, 0., 1.)
            for t in np.linspace(0., np.pi/2, cfg.half_body+1)[:-1]]
    return [_main(cfg), loft(cfg, body)]


DESIGNS = dict(crm=transport, bwb=_bwb, joined_wing=lambda cfg: _closed_wing(cfg, True),
               box_wing=lambda cfg: _closed_wing(cfg, False),
               twin_tail=_twin_tail, downstream_body=_downstream_body)


def design_mesh(name, *, config="design", n=None, wake_panels=1, symmetry=True, wake_chords=12.):
    """Pass a preset or MeshConfig. n is the compact study resolution."""
    if n is not None:
        config = MeshConfig(n, 2*n, max(6, n))
    cfg = PRESETS[config] if isinstance(config, str) else config
    model = candidate_mesh(*mirror_parts(DESIGNS[name](cfg)), reference_area=4., reference_chord=1.,
                           wake_panels=wake_panels, wake_chords=wake_chords)
    return model if symmetry else replace(model, symmetry=False)
