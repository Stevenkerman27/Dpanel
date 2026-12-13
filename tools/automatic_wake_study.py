"""Exercise the unlabeled wall path on the repository's BWB mesh."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from panel.automatic_wake import candidate_mesh, solve_active_wakes

ROOT = Path(__file__).resolve().parents[1]


def bwb_mesh():
    source = Path("cases/geom_robust/surfaces/bwb_s055/surface.json")
    data = json.loads((ROOT/source).read_text())
    wall, local = np.unique(data["faces"], return_inverse=True)
    half = np.asarray(data["coordinates"])[wall]
    faces = local.reshape(-1, 3)
    positive = np.flatnonzero(half[:, 1] > 1e-10)
    mirror = np.arange(len(half))
    mirror[positive] = len(half) + np.arange(len(positive))
    xyz = np.vstack((half, half[positive]*[1., -1., 1.]))
    faces = np.vstack((faces, mirror[faces][:, ::-1]))
    mesh = candidate_mesh(xyz, faces, reference_area=data["reference_area"],
                          reference_chord=data["reference_chord"])
    return source, mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["bwb"], default="bwb")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source, mesh = bwb_mesh()
    model, state, receipt = solve_active_wakes(mesh, 4., assembly_device=args.device)
    report = dict(input=source.as_posix(), case=args.case, faces=len(mesh.faces), alpha_deg=4.,
                  kutta_rows=[len(g.te_pairs) for g in model.groups], wake_selection=receipt,
                  CL_pressure=state["CL"], CL_gamma=state["CL_gamma"],
                  pressure_kutta_rms=state["pressure_kutta_rms"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
