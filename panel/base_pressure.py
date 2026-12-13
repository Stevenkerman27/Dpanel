"""Prescribed separation and base pressure: integrated load correction only."""
import torch


def base_fraction(faces, level):
    """Exact area fraction where the triangle's linear level field is positive."""
    values = level[faces]
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite separation field")
    if level.requires_grad and (values == 0).any():
        raise ValueError("Separation front crosses a vertex; use one-sided derivatives")
    a, b, c = values.sort(dim=1).values.unbind(1)
    one = (c > 0) & (b <= 0)
    two = (b > 0) & (a <= 0)
    fraction = (a > 0).to(level.dtype)
    fraction[one] = c[one]**2 / ((c-a)[one]*(c-b)[one])
    fraction[two] = 1-a[two]**2 / ((b-a)[two]*(c-a)[two])
    return fraction


def separated_force(xyz, faces, cp, level, base_cp):
    """Integrated force/q on outward triangles. Positive level denotes the base.

    The caller supplies the separation field and measured/modelled Cp_base.
    This is a one-way pressure model; the outer potential remains attached.
    """
    faces = torch.as_tensor(faces, device=xyz.device, dtype=torch.long)
    cp = torch.as_tensor(cp, device=xyz.device, dtype=xyz.dtype)
    level = torch.as_tensor(level, device=xyz.device, dtype=xyz.dtype)
    base = torch.as_tensor(base_cp, device=xyz.device, dtype=xyz.dtype)
    if (level.shape != (len(xyz),) or cp.shape != (len(faces),) or base.ndim
            or not torch.isfinite(base) or not torch.isfinite(cp).all()):
        raise ValueError("Expected nodal level, face pressures and scalar base Cp")
    a, b, c = xyz[faces].unbind(1)
    area_vector = .5*torch.linalg.cross(b-a, c-a)
    fraction = base_fraction(faces, level)
    pressure = cp + fraction*(base-cp)
    return -(pressure[:, None]*area_vector).sum(0)
