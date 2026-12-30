"""Fused FP64 Triton kernels for CUDA weak doublet assembly, potentials, and regularized sheets.

Activated automatically on CUDA when `triton` is available (e.g. Linux RTX PRO 6000);
silently unavailable on CPU or platforms without Triton, where callers fall back to
exact PyTorch tensor blocks. Every kernel preserves full IEEE-754 float64 precision
(explicit float64 typed constants) and the exact self-face / singularity checks.
"""
from __future__ import annotations

import math
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # noqa: BLE001
    triton = None
    tl = None
    HAS_TRITON = False

_INV4PI = 1.0 / (4.0 * math.pi)
_ONE_THIRD = 1.0 / 3.0


def triton_available(device) -> bool:
    if not HAS_TRITON:
        return False
    dev = torch.device(device)
    return dev.type == "cuda" and torch.cuda.is_available()


if HAS_TRITON:
    @triton.jit
    def _doublet_row_eval(
        px, py, pz,
        t0x, t0y, t0z, t1x, t1y, t1z, t2x, t2y, t2z,
        nx, ny, nz, ctrx, ctry, ctrz,
        g0x, g0y, g0z, g1x, g1y, g1z, g2x, g2y, g2z,
        ll0, ll1, ll2,
        o0x, o0y, o0z, o1x, o1y, o1z, o2x, o2y, o2z,
        is_self,
        CHECK_SELF: tl.constexpr,
    ):
        """Evaluate P1 doublet rows (r0, r1, r2) and singularity flags in FP64 registers."""
        inv4pi = tl.full([1, 1], 0.07957747154594767, dtype=tl.float64)
        one_third = tl.full([1, 1], 0.3333333333333333, dtype=tl.float64)
        neg_half = tl.full([1, 1], -0.5, dtype=tl.float64)
        two = tl.full([1, 1], 2.0, dtype=tl.float64)
        one = tl.full([1, 1], 1.0, dtype=tl.float64)
        zero = tl.full([1, 1], 0.0, dtype=tl.float64)

        ax = t0x - px; ay = t0y - py; az = t0z - pz
        bx = t1x - px; by = t1y - py; bz = t1z - pz
        cx = t2x - px; cy = t2y - py; cz = t2z - pz

        L0 = tl.sqrt(ax * ax + ay * ay + az * az)
        L1 = tl.sqrt(bx * bx + by * by + bz * bz)
        L2 = tl.sqrt(cx * cx + cy * cy + cz * cz)
        bad_v = (L0 == zero) | (L1 == zero) | (L2 == zero)

        ab = ax * bx + ay * by + az * bz
        bc = bx * cx + by * cy + bz * cz
        ca = cx * ax + cy * ay + cz * az
        den = L0 * L1 * L2 + ab * L2 + bc * L0 + ca * L1
        num = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
        D = -two * tl.extra.cuda.libdevice.atan2(num, den) * inv4pi
        h = -(ax * nx + ay * ny + az * nz)

        # Edge 0: (a, b)
        crx = ay * bz - az * by; cry = az * bx - ax * bz; crz = ax * by - ay * bx
        op0 = ab < zero
        p0 = tl.where(op0, (crx * crx + cry * cry + crz * crz) / tl.where(op0, L0 * L1 - ab, one), L0 * L1 + ab)
        gap0 = two * p0 / (L0 + L1 + ll0)
        bad_g = gap0 <= zero
        lg0 = tl.extra.cuda.libdevice.log1p(two * ll0 / tl.where(gap0 > zero, gap0, one))
        gdx = -o0x * lg0; gdy = -o0y * lg0; gdz = -o0z * lg0

        # Edge 1: (b, c)
        crx = by * cz - bz * cy; cry = bz * cx - bx * cz; crz = bx * cy - by * cx
        op1 = bc < zero
        p1 = tl.where(op1, (crx * crx + cry * cry + crz * crz) / tl.where(op1, L1 * L2 - bc, one), L1 * L2 + bc)
        gap1 = two * p1 / (L1 + L2 + ll1)
        bad_g = bad_g | (gap1 <= zero)
        lg1 = tl.extra.cuda.libdevice.log1p(two * ll1 / tl.where(gap1 > zero, gap1, one))
        gdx -= o1x * lg1; gdy -= o1y * lg1; gdz -= o1z * lg1

        # Edge 2: (c, a)
        crx = cy * az - cz * ay; cry = cz * ax - cx * az; crz = cx * ay - cy * ax
        op2 = ca < zero
        p2 = tl.where(op2, (crx * crx + cry * cry + crz * crz) / tl.where(op2, L2 * L0 - ca, one), L2 * L0 + ca)
        gap2 = two * p2 / (L2 + L0 + ll2)
        bad_g = bad_g | (gap2 <= zero)
        lg2 = tl.extra.cuda.libdevice.log1p(two * ll2 / tl.where(gap2 > zero, gap2, one))
        gdx -= o2x * lg2; gdy -= o2y * lg2; gdz -= o2z * lg2

        dx = px - ctrx; dy = py - ctry; dz = pz - ctrz
        Mx = dx * D + h * gdx * inv4pi
        My = dy * D + h * gdy * inv4pi
        Mz = dz * D + h * gdz * inv4pi
        D3 = D * one_third
        r0 = D3 + Mx * g0x + My * g0y + Mz * g0z
        r1 = D3 + Mx * g1x + My * g1y + Mz * g1z
        r2 = D3 + Mx * g2x + My * g2y + Mz * g2z

        if CHECK_SELF:
            b0 = neg_half * (one_third + dx * g0x + dy * g0y + dz * g0z)
            b1 = neg_half * (one_third + dx * g1x + dy * g1y + dz * g1z)
            b2 = neg_half * (one_third + dx * g2x + dy * g2y + dz * g2z)
            r0 = tl.where(is_self, b0, r0)
            r1 = tl.where(is_self, b1, r1)
            r2 = tl.where(is_self, b2, r2)
        return r0, r1, r2, bad_v, bad_g


    @triton.jit(do_not_specialize=["nf", "S_n", "ndof", "target_face_offset"])
    def _weak_doublet_A_kernel(
        pts_ptr, wts_ptr, td_ptr, sd_ptr,
        t0_ptr, t1_ptr, t2_ptr, n_ptr, ctr_ptr, G_ptr, ll_ptr, out_ptr,
        A_ptr, bad_ptr,
        nf, S_n, ndof, target_face_offset,
        N_QUAD: tl.constexpr, SELF_FACES: tl.constexpr,
        BLOCK_F: tl.constexpr, BLOCK_S: tl.constexpr,
    ):
        pid_f = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_f = offs_f < nf
        mask_s = offs_s < S_n
        mask_fs = mask_f[:, None] & mask_s[None, :]

        # Load source invariants once per (BLOCK_F, BLOCK_S) tile
        t0x = tl.load(t0_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        t0y = tl.load(t0_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        t0z = tl.load(t0_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        t1x = tl.load(t1_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
        t1y = tl.load(t1_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        t1z = tl.load(t1_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        t2x = tl.load(t2_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        t2y = tl.load(t2_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
        t2z = tl.load(t2_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        nx = tl.load(n_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        ny = tl.load(n_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        nz = tl.load(n_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
        ctrx = tl.load(ctr_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        ctry = tl.load(ctr_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        ctrz = tl.load(ctr_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        g0x = tl.load(G_ptr + offs_s * 9 + 0, mask=mask_s, other=0.0)[None, :]
        g0y = tl.load(G_ptr + offs_s * 9 + 1, mask=mask_s, other=0.0)[None, :]
        g0z = tl.load(G_ptr + offs_s * 9 + 2, mask=mask_s, other=0.0)[None, :]
        g1x = tl.load(G_ptr + offs_s * 9 + 3, mask=mask_s, other=0.0)[None, :]
        g1y = tl.load(G_ptr + offs_s * 9 + 4, mask=mask_s, other=0.0)[None, :]
        g1z = tl.load(G_ptr + offs_s * 9 + 5, mask=mask_s, other=0.0)[None, :]
        g2x = tl.load(G_ptr + offs_s * 9 + 6, mask=mask_s, other=0.0)[None, :]
        g2y = tl.load(G_ptr + offs_s * 9 + 7, mask=mask_s, other=0.0)[None, :]
        g2z = tl.load(G_ptr + offs_s * 9 + 8, mask=mask_s, other=0.0)[None, :]
        ll0 = tl.load(ll_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
        ll1 = tl.load(ll_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
        ll2 = tl.load(ll_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
        o0x = tl.load(out_ptr + offs_s * 9 + 0, mask=mask_s, other=0.0)[None, :]
        o0y = tl.load(out_ptr + offs_s * 9 + 1, mask=mask_s, other=0.0)[None, :]
        o0z = tl.load(out_ptr + offs_s * 9 + 2, mask=mask_s, other=0.0)[None, :]
        o1x = tl.load(out_ptr + offs_s * 9 + 3, mask=mask_s, other=0.0)[None, :]
        o1y = tl.load(out_ptr + offs_s * 9 + 4, mask=mask_s, other=0.0)[None, :]
        o1z = tl.load(out_ptr + offs_s * 9 + 5, mask=mask_s, other=0.0)[None, :]
        o2x = tl.load(out_ptr + offs_s * 9 + 6, mask=mask_s, other=0.0)[None, :]
        o2y = tl.load(out_ptr + offs_s * 9 + 7, mask=mask_s, other=0.0)[None, :]
        o2z = tl.load(out_ptr + offs_s * 9 + 8, mask=mask_s, other=0.0)[None, :]

        is_self = (offs_f[:, None] + target_face_offset) == offs_s[None, :]

        L00 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L01 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L02 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L10 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L11 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L12 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L20 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L21 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L22 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        any_v = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.int1)
        any_g = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.int1)

        for q in range(0, N_QUAD):
            qbase = (offs_f * N_QUAD + q) * 3
            px = tl.load(pts_ptr + qbase + 0, mask=mask_f, other=0.0)[:, None]
            py = tl.load(pts_ptr + qbase + 1, mask=mask_f, other=0.0)[:, None]
            pz = tl.load(pts_ptr + qbase + 2, mask=mask_f, other=10.0)[:, None]
            w0 = tl.load(wts_ptr + qbase + 0, mask=mask_f, other=0.0)[:, None]
            w1 = tl.load(wts_ptr + qbase + 1, mask=mask_f, other=0.0)[:, None]
            w2 = tl.load(wts_ptr + qbase + 2, mask=mask_f, other=0.0)[:, None]

            r0, r1, r2, bv, bg = _doublet_row_eval(
                px, py, pz,
                t0x, t0y, t0z, t1x, t1y, t1z, t2x, t2y, t2z,
                nx, ny, nz, ctrx, ctry, ctrz,
                g0x, g0y, g0z, g1x, g1y, g1z, g2x, g2y, g2z,
                ll0, ll1, ll2,
                o0x, o0y, o0z, o1x, o1y, o1z, o2x, o2y, o2z,
                is_self, SELF_FACES,
            )
            any_v = any_v | (bv & mask_fs)
            any_g = any_g | (bg & mask_fs)
            L00 += w0 * r0; L01 += w0 * r1; L02 += w0 * r2
            L10 += w1 * r0; L11 += w1 * r1; L12 += w1 * r2
            L20 += w2 * r0; L21 += w2 * r1; L22 += w2 * r2

        if tl.max(any_v.to(tl.int32)) != 0:
            tl.atomic_or(bad_ptr + 1, 1)
        if tl.max(any_g.to(tl.int32)) != 0:
            tl.atomic_or(bad_ptr + 2, 1)

        td0 = tl.load(td_ptr + offs_f * 3 + 0, mask=mask_f, other=0)[:, None] * ndof
        td1 = tl.load(td_ptr + offs_f * 3 + 1, mask=mask_f, other=0)[:, None] * ndof
        td2 = tl.load(td_ptr + offs_f * 3 + 2, mask=mask_f, other=0)[:, None] * ndof
        sd0 = tl.load(sd_ptr + offs_s * 3 + 0, mask=mask_s, other=0)[None, :]
        sd1 = tl.load(sd_ptr + offs_s * 3 + 1, mask=mask_s, other=0)[None, :]
        sd2 = tl.load(sd_ptr + offs_s * 3 + 2, mask=mask_s, other=0)[None, :]

        tl.atomic_add(A_ptr + td0 + sd0, L00, mask=mask_fs)
        tl.atomic_add(A_ptr + td0 + sd1, L01, mask=mask_fs)
        tl.atomic_add(A_ptr + td0 + sd2, L02, mask=mask_fs)
        tl.atomic_add(A_ptr + td1 + sd0, L10, mask=mask_fs)
        tl.atomic_add(A_ptr + td1 + sd1, L11, mask=mask_fs)
        tl.atomic_add(A_ptr + td1 + sd2, L12, mask=mask_fs)
        tl.atomic_add(A_ptr + td2 + sd0, L20, mask=mask_fs)
        tl.atomic_add(A_ptr + td2 + sd1, L21, mask=mask_fs)
        tl.atomic_add(A_ptr + td2 + sd2, L22, mask=mask_fs)


    @triton.jit(do_not_specialize=["nf", "S_n", "ng"])
    def _weak_doublet_W_kernel(
        pts_ptr, wts_ptr, td_ptr,
        t0_ptr, t1_ptr, t2_ptr, n_ptr, ctr_ptr, G_ptr, ll_ptr, out_ptr,
        b0_ptr, b1_ptr, b2_ptr,
        W_ptr, bad_ptr,
        nf, S_n, ng,
        N_QUAD: tl.constexpr,
        BLOCK_F: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_G: tl.constexpr,
    ):
        pid_f = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_f = offs_f < nf
        mask_s = offs_s < S_n
        mask_fs = mask_f[:, None] & mask_s[None, :]

        t0x = tl.load(t0_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        t0y = tl.load(t0_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        t0z = tl.load(t0_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        t1x = tl.load(t1_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
        t1y = tl.load(t1_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        t1z = tl.load(t1_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        t2x = tl.load(t2_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        t2y = tl.load(t2_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
        t2z = tl.load(t2_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        nx = tl.load(n_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        ny = tl.load(n_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        nz = tl.load(n_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
        ctrx = tl.load(ctr_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        ctry = tl.load(ctr_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        ctrz = tl.load(ctr_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        g0x = tl.load(G_ptr + offs_s * 9 + 0, mask=mask_s, other=0.0)[None, :]
        g0y = tl.load(G_ptr + offs_s * 9 + 1, mask=mask_s, other=0.0)[None, :]
        g0z = tl.load(G_ptr + offs_s * 9 + 2, mask=mask_s, other=0.0)[None, :]
        g1x = tl.load(G_ptr + offs_s * 9 + 3, mask=mask_s, other=0.0)[None, :]
        g1y = tl.load(G_ptr + offs_s * 9 + 4, mask=mask_s, other=0.0)[None, :]
        g1z = tl.load(G_ptr + offs_s * 9 + 5, mask=mask_s, other=0.0)[None, :]
        g2x = tl.load(G_ptr + offs_s * 9 + 6, mask=mask_s, other=0.0)[None, :]
        g2y = tl.load(G_ptr + offs_s * 9 + 7, mask=mask_s, other=0.0)[None, :]
        g2z = tl.load(G_ptr + offs_s * 9 + 8, mask=mask_s, other=0.0)[None, :]
        ll0 = tl.load(ll_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
        ll1 = tl.load(ll_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
        ll2 = tl.load(ll_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
        o0x = tl.load(out_ptr + offs_s * 9 + 0, mask=mask_s, other=0.0)[None, :]
        o0y = tl.load(out_ptr + offs_s * 9 + 1, mask=mask_s, other=0.0)[None, :]
        o0z = tl.load(out_ptr + offs_s * 9 + 2, mask=mask_s, other=0.0)[None, :]
        o1x = tl.load(out_ptr + offs_s * 9 + 3, mask=mask_s, other=0.0)[None, :]
        o1y = tl.load(out_ptr + offs_s * 9 + 4, mask=mask_s, other=0.0)[None, :]
        o1z = tl.load(out_ptr + offs_s * 9 + 5, mask=mask_s, other=0.0)[None, :]
        o2x = tl.load(out_ptr + offs_s * 9 + 6, mask=mask_s, other=0.0)[None, :]
        o2y = tl.load(out_ptr + offs_s * 9 + 7, mask=mask_s, other=0.0)[None, :]
        o2z = tl.load(out_ptr + offs_s * 9 + 8, mask=mask_s, other=0.0)[None, :]

        zero = tl.full([1, 1], 0.0, dtype=tl.float64)
        L00 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L01 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L02 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L10 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L11 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L12 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L20 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L21 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        L22 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        any_v = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.int1)
        any_g = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.int1)
        dummy_self = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.int1)

        for q in range(0, N_QUAD):
            qbase = (offs_f * N_QUAD + q) * 3
            px = tl.load(pts_ptr + qbase + 0, mask=mask_f, other=0.0)[:, None]
            py = tl.load(pts_ptr + qbase + 1, mask=mask_f, other=0.0)[:, None]
            pz = tl.load(pts_ptr + qbase + 2, mask=mask_f, other=10.0)[:, None]
            w0 = tl.load(wts_ptr + qbase + 0, mask=mask_f, other=0.0)[:, None]
            w1 = tl.load(wts_ptr + qbase + 1, mask=mask_f, other=0.0)[:, None]
            w2 = tl.load(wts_ptr + qbase + 2, mask=mask_f, other=0.0)[:, None]

            r0, r1, r2, bv, bg = _doublet_row_eval(
                px, py, pz,
                t0x, t0y, t0z, t1x, t1y, t1z, t2x, t2y, t2z,
                nx, ny, nz, ctrx, ctry, ctrz,
                g0x, g0y, g0z, g1x, g1y, g1z, g2x, g2y, g2z,
                ll0, ll1, ll2,
                o0x, o0y, o0z, o1x, o1y, o1z, o2x, o2y, o2z,
                dummy_self, False,
            )
            any_v = any_v | (bv & mask_fs)
            any_g = any_g | (bg & mask_fs)
            L00 += w0 * r0; L01 += w0 * r1; L02 += w0 * r2
            L10 += w1 * r0; L11 += w1 * r1; L12 += w1 * r2
            L20 += w2 * r0; L21 += w2 * r1; L22 += w2 * r2

        if tl.max(any_v.to(tl.int32)) != 0:
            tl.atomic_or(bad_ptr + 1, 1)
        if tl.max(any_g.to(tl.int32)) != 0:
            tl.atomic_or(bad_ptr + 2, 1)

        L00 = tl.where(mask_fs, L00, zero); L01 = tl.where(mask_fs, L01, zero); L02 = tl.where(mask_fs, L02, zero)
        L10 = tl.where(mask_fs, L10, zero); L11 = tl.where(mask_fs, L11, zero); L12 = tl.where(mask_fs, L12, zero)
        L20 = tl.where(mask_fs, L20, zero); L21 = tl.where(mask_fs, L21, zero); L22 = tl.where(mask_fs, L22, zero)

        td0 = tl.load(td_ptr + offs_f * 3 + 0, mask=mask_f, other=0)[:, None] * ng
        td1 = tl.load(td_ptr + offs_f * 3 + 1, mask=mask_f, other=0)[:, None] * ng
        td2 = tl.load(td_ptr + offs_f * 3 + 2, mask=mask_f, other=0)[:, None] * ng

        for g0 in range(0, ng, BLOCK_G):
            offs_g = g0 + tl.arange(0, BLOCK_G)
            mask_g = offs_g < ng
            mask_sg = mask_s[:, None] & mask_g[None, :]
            mask_fg = mask_f[:, None] & mask_g[None, :]
            idx_sg = offs_s[:, None] * ng + offs_g[None, :]
            B0 = tl.load(b0_ptr + idx_sg, mask=mask_sg, other=0.0)
            B1 = tl.load(b1_ptr + idx_sg, mask=mask_sg, other=0.0)
            B2 = tl.load(b2_ptr + idx_sg, mask=mask_sg, other=0.0)
            c0 = tl.dot(L00, B0, input_precision="ieee") + tl.dot(L01, B1, input_precision="ieee") + tl.dot(L02, B2, input_precision="ieee")
            c1 = tl.dot(L10, B0, input_precision="ieee") + tl.dot(L11, B1, input_precision="ieee") + tl.dot(L12, B2, input_precision="ieee")
            c2 = tl.dot(L20, B0, input_precision="ieee") + tl.dot(L21, B1, input_precision="ieee") + tl.dot(L22, B2, input_precision="ieee")
            tl.atomic_add(W_ptr + td0 + offs_g[None, :], c0, mask=mask_fg)
            tl.atomic_add(W_ptr + td1 + offs_g[None, :], c1, mask=mask_fg)
            tl.atomic_add(W_ptr + td2 + offs_g[None, :], c2, mask=mask_fg)


    @triton.jit(do_not_specialize=["T_n", "S_n"])
    def _doublet_potential_kernel(
        X_ptr,
        t0_ptr, t1_ptr, t2_ptr, n_ptr, ctr_ptr, G_ptr, ll_ptr, out_ptr,
        mu_ptr, res_ptr, bad_ptr,
        T_n, S_n,
        BLOCK_T: tl.constexpr, BLOCK_S: tl.constexpr, CHUNK_S: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < T_n
        px = tl.load(X_ptr + offs_t * 3 + 0, mask=mask_t, other=0.0)[:, None]
        py = tl.load(X_ptr + offs_t * 3 + 1, mask=mask_t, other=0.0)[:, None]
        pz = tl.load(X_ptr + offs_t * 3 + 2, mask=mask_t, other=10.0)[:, None]
        acc = tl.zeros([BLOCK_T], dtype=tl.float64)
        zero = tl.full([1, 1], 0.0, dtype=tl.float64)
        any_v = tl.zeros([BLOCK_T, BLOCK_S], dtype=tl.int1)
        any_g = tl.zeros([BLOCK_T, BLOCK_S], dtype=tl.int1)
        dummy_self = tl.zeros([BLOCK_T, BLOCK_S], dtype=tl.int1)

        s_start = pid_c * CHUNK_S
        s_end = tl.minimum(s_start + CHUNK_S, S_n)
        for s0 in range(s_start, s_end, BLOCK_S):
            offs_s = s0 + tl.arange(0, BLOCK_S)
            mask_s = offs_s < s_end
            mask_ts = mask_t[:, None] & mask_s[None, :]
            t0x = tl.load(t0_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
            t0y = tl.load(t0_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
            t0z = tl.load(t0_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
            t1x = tl.load(t1_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
            t1y = tl.load(t1_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
            t1z = tl.load(t1_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
            t2x = tl.load(t2_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
            t2y = tl.load(t2_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
            t2z = tl.load(t2_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
            nx = tl.load(n_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
            ny = tl.load(n_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
            nz = tl.load(n_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
            ctrx = tl.load(ctr_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
            ctry = tl.load(ctr_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
            ctrz = tl.load(ctr_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
            g0x = tl.load(G_ptr + offs_s * 9 + 0, mask=mask_s, other=0.0)[None, :]
            g0y = tl.load(G_ptr + offs_s * 9 + 1, mask=mask_s, other=0.0)[None, :]
            g0z = tl.load(G_ptr + offs_s * 9 + 2, mask=mask_s, other=0.0)[None, :]
            g1x = tl.load(G_ptr + offs_s * 9 + 3, mask=mask_s, other=0.0)[None, :]
            g1y = tl.load(G_ptr + offs_s * 9 + 4, mask=mask_s, other=0.0)[None, :]
            g1z = tl.load(G_ptr + offs_s * 9 + 5, mask=mask_s, other=0.0)[None, :]
            g2x = tl.load(G_ptr + offs_s * 9 + 6, mask=mask_s, other=0.0)[None, :]
            g2y = tl.load(G_ptr + offs_s * 9 + 7, mask=mask_s, other=0.0)[None, :]
            g2z = tl.load(G_ptr + offs_s * 9 + 8, mask=mask_s, other=0.0)[None, :]
            ll0 = tl.load(ll_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
            ll1 = tl.load(ll_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
            ll2 = tl.load(ll_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
            o0x = tl.load(out_ptr + offs_s * 9 + 0, mask=mask_s, other=0.0)[None, :]
            o0y = tl.load(out_ptr + offs_s * 9 + 1, mask=mask_s, other=0.0)[None, :]
            o0z = tl.load(out_ptr + offs_s * 9 + 2, mask=mask_s, other=0.0)[None, :]
            o1x = tl.load(out_ptr + offs_s * 9 + 3, mask=mask_s, other=0.0)[None, :]
            o1y = tl.load(out_ptr + offs_s * 9 + 4, mask=mask_s, other=0.0)[None, :]
            o1z = tl.load(out_ptr + offs_s * 9 + 5, mask=mask_s, other=0.0)[None, :]
            o2x = tl.load(out_ptr + offs_s * 9 + 6, mask=mask_s, other=0.0)[None, :]
            o2y = tl.load(out_ptr + offs_s * 9 + 7, mask=mask_s, other=0.0)[None, :]
            o2z = tl.load(out_ptr + offs_s * 9 + 8, mask=mask_s, other=0.0)[None, :]

            r0, r1, r2, bv, bg = _doublet_row_eval(
                px, py, pz,
                t0x, t0y, t0z, t1x, t1y, t1z, t2x, t2y, t2z,
                nx, ny, nz, ctrx, ctry, ctrz,
                g0x, g0y, g0z, g1x, g1y, g1z, g2x, g2y, g2z,
                ll0, ll1, ll2,
                o0x, o0y, o0z, o1x, o1y, o1z, o2x, o2y, o2z,
                dummy_self, False,
            )
            any_v = any_v | (bv & mask_ts)
            any_g = any_g | (bg & mask_ts)
            m0 = tl.load(mu_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
            m1 = tl.load(mu_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
            m2 = tl.load(mu_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
            val = tl.where(mask_ts, r0 * m0 + r1 * m1 + r2 * m2, zero)
            acc += tl.sum(val, axis=1)

        if tl.max(any_v.to(tl.int32)) != 0:
            tl.atomic_or(bad_ptr + 0, 1)
        if tl.max(any_g.to(tl.int32)) != 0:
            tl.atomic_or(bad_ptr + 1, 1)
        tl.atomic_add(res_ptr + offs_t, acc, mask=mask_t)


    @triton.jit(do_not_specialize=["B_n", "F_n"])
    def _reg_area_vel_kernel(
        pts_ptr, src_ptr, w_ptr, core2_ptr, area2_ptr, gamma_ptr,
        out_ptr, B_n, F_n, Q_n: tl.constexpr,
        BLOCK_B: tl.constexpr, BLOCK_F: tl.constexpr, CHUNK_F: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        mask_b = offs_b < B_n
        px = tl.load(pts_ptr + offs_b * 3 + 0, mask=mask_b, other=0.0)[:, None]
        py = tl.load(pts_ptr + offs_b * 3 + 1, mask=mask_b, other=0.0)[:, None]
        pz = tl.load(pts_ptr + offs_b * 3 + 2, mask=mask_b, other=0.0)[:, None]
        zero = tl.full([1, 1], 0.0, dtype=tl.float64)
        vx = tl.zeros([BLOCK_B], dtype=tl.float64)
        vy = tl.zeros([BLOCK_B], dtype=tl.float64)
        vz = tl.zeros([BLOCK_B], dtype=tl.float64)

        f_start = pid_c * CHUNK_F
        f_end = tl.minimum(f_start + CHUNK_F, F_n)
        for f0 in range(f_start, f_end, BLOCK_F):
            offs_f = f0 + tl.arange(0, BLOCK_F)
            mask_f = offs_f < f_end
            mask_bf = mask_b[:, None] & mask_f[None, :]
            c2 = tl.load(core2_ptr + offs_f, mask=mask_f, other=1.0)[None, :]
            a2 = tl.load(area2_ptr + offs_f, mask=mask_f, other=0.0)[None, :]
            gx = tl.load(gamma_ptr + offs_f * 3 + 0, mask=mask_f, other=0.0)[None, :]
            gy = tl.load(gamma_ptr + offs_f * 3 + 1, mask=mask_f, other=0.0)[None, :]
            gz = tl.load(gamma_ptr + offs_f * 3 + 2, mask=mask_f, other=0.0)[None, :]
            ix = tl.zeros([BLOCK_B, BLOCK_F], dtype=tl.float64)
            iy = tl.zeros([BLOCK_B, BLOCK_F], dtype=tl.float64)
            iz = tl.zeros([BLOCK_B, BLOCK_F], dtype=tl.float64)
            for q in range(0, Q_n):
                wq = tl.load(w_ptr + q)
                sidx = (offs_f * Q_n + q) * 3
                sx = tl.load(src_ptr + sidx + 0, mask=mask_f, other=0.0)[None, :]
                sy = tl.load(src_ptr + sidx + 1, mask=mask_f, other=0.0)[None, :]
                sz = tl.load(src_ptr + sidx + 2, mask=mask_f, other=0.0)[None, :]
                rx = px - sx; ry = py - sy; rz = pz - sz
                d2 = rx * rx + ry * ry + rz * rz + c2
                inv_d3 = wq / (d2 * tl.sqrt(d2))
                ix += inv_d3 * rx
                iy += inv_d3 * ry
                iz += inv_d3 * rz
            ix = tl.where(mask_bf, ix * a2, zero)
            iy = tl.where(mask_bf, iy * a2, zero)
            iz = tl.where(mask_bf, iz * a2, zero)
            vx += tl.sum(gy * iz - gz * iy, axis=1)
            vy += tl.sum(gz * ix - gx * iz, axis=1)
            vz += tl.sum(gx * iy - gy * ix, axis=1)

        tl.atomic_add(out_ptr + offs_b * 3 + 0, vx, mask=mask_b)
        tl.atomic_add(out_ptr + offs_b * 3 + 1, vy, mask=mask_b)
        tl.atomic_add(out_ptr + offs_b * 3 + 2, vz, mask=mask_b)


    @triton.jit
    def _edge_vjp(
        rkx, rky, rkz, rlx, rly, rlz,
        Lk, Ll, dotr, ll_e, ox, oy, oz,
        d_gdx, d_gdy, d_gdz,
    ):
        """Reverse-mode VJP for one triangle edge contribution to gd."""
        zero = tl.full([1, 1], 0.0, dtype=tl.float64)
        one = tl.full([1, 1], 1.0, dtype=tl.float64)
        two = tl.full([1, 1], 2.0, dtype=tl.float64)

        crx = rky * rlz - rkz * rly
        cry = rkz * rlx - rkx * rlz
        crz = rkx * rly - rky * rlx
        op = dotr < zero
        prod = Lk * Ll
        safe_denom = tl.where(op, prod - dotr, one)
        cr2 = crx * crx + cry * cry + crz * crz
        plus = tl.where(op, cr2 / safe_denom, prod + dotr)
        s_sum = Lk + Ll + ll_e
        gap = two * plus / s_sum
        safe_g = tl.where(gap > zero, gap, one)
        lg = tl.extra.cuda.libdevice.log1p(two * ll_e / safe_g)

        d_ox = -d_gdx * lg
        d_oy = -d_gdy * lg
        d_oz = -d_gdz * lg
        d_lg = -(d_gdx * ox + d_gdy * oy + d_gdz * oz)

        g2l = gap + two * ll_e
        safe_g2l = tl.where(g2l > zero, g2l, one)
        d_ll_e = d_lg * (two / safe_g2l)
        d_gap = -d_lg * (two * ll_e) / (safe_g * safe_g2l)

        inv_s = one / s_sum
        d_plus = d_gap * (two * inv_s)
        d_s = -d_gap * (gap * inv_s)
        d_Lk = d_s
        d_Ll = d_s
        d_ll_e += d_s

        d_cr2 = tl.where(op, d_plus / safe_denom, zero)
        d_denom = tl.where(op, -d_plus * (plus / safe_denom), zero)
        d_prod = tl.where(op, d_denom, d_plus)
        d_dotr = tl.where(op, -d_denom, d_plus)
        d_Lk += d_prod * Ll
        d_Ll += d_prod * Lk

        c2 = two * d_cr2
        vx = c2 * crx
        vy = c2 * cry
        vz = c2 * crz
        d_rkx = d_dotr * rlx + (rly * vz - rlz * vy)
        d_rky = d_dotr * rly + (rlz * vx - rlx * vz)
        d_rkz = d_dotr * rlz + (rlx * vy - rly * vx)
        d_rlx = d_dotr * rkx + (vy * rkz - vz * rky)
        d_rly = d_dotr * rky + (vz * rkx - vx * rkz)
        d_rlz = d_dotr * rkz + (vx * rky - vy * rkx)
        return (
            d_rkx, d_rky, d_rkz, d_rlx, d_rly, d_rlz,
            d_Lk, d_Ll, d_ll_e, d_ox, d_oy, d_oz,
        )


    @triton.jit(do_not_specialize=["nf", "S_n", "mat_cols", "target_face_offset"])
    def _weak_doublet_bwd_kernel(
        pts_ptr, wts_ptr, td_ptr, sd_ptr,
        t0_ptr, t1_ptr, t2_ptr, n_ptr, ctr_ptr, G_ptr, ll_ptr, out_ptr,
        mat_grad_ptr, b0_ptr, b1_ptr, b2_ptr,
        d_pts_ptr, d_wts_ptr, d_src_ptr,
        nf, S_n, mat_cols, target_face_offset,
        N_QUAD: tl.constexpr, SELF_FACES: tl.constexpr, HAS_BASIS: tl.constexpr,
        BLOCK_F: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_G: tl.constexpr,
    ):
        pid_f = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_f = offs_f < nf
        mask_s = offs_s < S_n
        mask_fs = mask_f[:, None] & mask_s[None, :]

        zero = tl.full([1, 1], 0.0, dtype=tl.float64)
        one = tl.full([1, 1], 1.0, dtype=tl.float64)
        two = tl.full([1, 1], 2.0, dtype=tl.float64)
        one_third = tl.full([1, 1], 0.3333333333333333, dtype=tl.float64)
        neg_half = tl.full([1, 1], -0.5, dtype=tl.float64)
        inv4pi = tl.full([1, 1], 0.07957747154594767, dtype=tl.float64)

        td0 = tl.load(td_ptr + offs_f * 3 + 0, mask=mask_f, other=0)[:, None] * mat_cols
        td1 = tl.load(td_ptr + offs_f * 3 + 1, mask=mask_f, other=0)[:, None] * mat_cols
        td2 = tl.load(td_ptr + offs_f * 3 + 2, mask=mask_f, other=0)[:, None] * mat_cols

        if HAS_BASIS:
            S00 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
            S01 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
            S02 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
            S10 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
            S11 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
            S12 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
            S20 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
            S21 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
            S22 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
            for g0 in range(0, mat_cols, BLOCK_G):
                offs_g = g0 + tl.arange(0, BLOCK_G)
                mask_g = offs_g < mat_cols
                mask_fg = mask_f[:, None] & mask_g[None, :]
                mask_gs = mask_g[:, None] & mask_s[None, :]
                gw0 = tl.load(mat_grad_ptr + td0 + offs_g[None, :], mask=mask_fg, other=0.0)
                gw1 = tl.load(mat_grad_ptr + td1 + offs_g[None, :], mask=mask_fg, other=0.0)
                gw2 = tl.load(mat_grad_ptr + td2 + offs_g[None, :], mask=mask_fg, other=0.0)
                idx_gs = offs_s[None, :] * mat_cols + offs_g[:, None]
                bt0 = tl.load(b0_ptr + idx_gs, mask=mask_gs, other=0.0)
                bt1 = tl.load(b1_ptr + idx_gs, mask=mask_gs, other=0.0)
                bt2 = tl.load(b2_ptr + idx_gs, mask=mask_gs, other=0.0)
                S00 += tl.dot(gw0, bt0, input_precision="ieee")
                S01 += tl.dot(gw0, bt1, input_precision="ieee")
                S02 += tl.dot(gw0, bt2, input_precision="ieee")
                S10 += tl.dot(gw1, bt0, input_precision="ieee")
                S11 += tl.dot(gw1, bt1, input_precision="ieee")
                S12 += tl.dot(gw1, bt2, input_precision="ieee")
                S20 += tl.dot(gw2, bt0, input_precision="ieee")
                S21 += tl.dot(gw2, bt1, input_precision="ieee")
                S22 += tl.dot(gw2, bt2, input_precision="ieee")
        else:
            sd0 = tl.load(sd_ptr + offs_s * 3 + 0, mask=mask_s, other=0)[None, :]
            sd1 = tl.load(sd_ptr + offs_s * 3 + 1, mask=mask_s, other=0)[None, :]
            sd2 = tl.load(sd_ptr + offs_s * 3 + 2, mask=mask_s, other=0)[None, :]
            S00 = tl.load(mat_grad_ptr + td0 + sd0, mask=mask_fs, other=0.0)
            S01 = tl.load(mat_grad_ptr + td0 + sd1, mask=mask_fs, other=0.0)
            S02 = tl.load(mat_grad_ptr + td0 + sd2, mask=mask_fs, other=0.0)
            S10 = tl.load(mat_grad_ptr + td1 + sd0, mask=mask_fs, other=0.0)
            S11 = tl.load(mat_grad_ptr + td1 + sd1, mask=mask_fs, other=0.0)
            S12 = tl.load(mat_grad_ptr + td1 + sd2, mask=mask_fs, other=0.0)
            S20 = tl.load(mat_grad_ptr + td2 + sd0, mask=mask_fs, other=0.0)
            S21 = tl.load(mat_grad_ptr + td2 + sd1, mask=mask_fs, other=0.0)
            S22 = tl.load(mat_grad_ptr + td2 + sd2, mask=mask_fs, other=0.0)

        t0x = tl.load(t0_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        t0y = tl.load(t0_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        t0z = tl.load(t0_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        t1x = tl.load(t1_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
        t1y = tl.load(t1_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        t1z = tl.load(t1_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        t2x = tl.load(t2_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        t2y = tl.load(t2_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
        t2z = tl.load(t2_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        nx = tl.load(n_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        ny = tl.load(n_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        nz = tl.load(n_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
        ctrx = tl.load(ctr_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        ctry = tl.load(ctr_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        ctrz = tl.load(ctr_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        g0x = tl.load(G_ptr + offs_s * 9 + 0, mask=mask_s, other=0.0)[None, :]
        g0y = tl.load(G_ptr + offs_s * 9 + 1, mask=mask_s, other=0.0)[None, :]
        g0z = tl.load(G_ptr + offs_s * 9 + 2, mask=mask_s, other=0.0)[None, :]
        g1x = tl.load(G_ptr + offs_s * 9 + 3, mask=mask_s, other=0.0)[None, :]
        g1y = tl.load(G_ptr + offs_s * 9 + 4, mask=mask_s, other=0.0)[None, :]
        g1z = tl.load(G_ptr + offs_s * 9 + 5, mask=mask_s, other=0.0)[None, :]
        g2x = tl.load(G_ptr + offs_s * 9 + 6, mask=mask_s, other=0.0)[None, :]
        g2y = tl.load(G_ptr + offs_s * 9 + 7, mask=mask_s, other=0.0)[None, :]
        g2z = tl.load(G_ptr + offs_s * 9 + 8, mask=mask_s, other=0.0)[None, :]
        ll0 = tl.load(ll_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
        ll1 = tl.load(ll_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
        ll2 = tl.load(ll_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
        o0x = tl.load(out_ptr + offs_s * 9 + 0, mask=mask_s, other=0.0)[None, :]
        o0y = tl.load(out_ptr + offs_s * 9 + 1, mask=mask_s, other=0.0)[None, :]
        o0z = tl.load(out_ptr + offs_s * 9 + 2, mask=mask_s, other=0.0)[None, :]
        o1x = tl.load(out_ptr + offs_s * 9 + 3, mask=mask_s, other=0.0)[None, :]
        o1y = tl.load(out_ptr + offs_s * 9 + 4, mask=mask_s, other=0.0)[None, :]
        o1z = tl.load(out_ptr + offs_s * 9 + 5, mask=mask_s, other=0.0)[None, :]
        o2x = tl.load(out_ptr + offs_s * 9 + 6, mask=mask_s, other=0.0)[None, :]
        o2y = tl.load(out_ptr + offs_s * 9 + 7, mask=mask_s, other=0.0)[None, :]
        o2z = tl.load(out_ptr + offs_s * 9 + 8, mask=mask_s, other=0.0)[None, :]

        is_self = (offs_f[:, None] + target_face_offset) == offs_s[None, :]

        acc_t0x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t0y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t0z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t1x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t1y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t1z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t2x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t2y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t2z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_nx = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ny = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_nz = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ctrx = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ctry = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ctrz = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_g0x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_g0y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_g0z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_g1x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_g1y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_g1z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_g2x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_g2y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_g2z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ll0 = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ll1 = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ll2 = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o0x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o0y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o0z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o1x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o1y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o1z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o2x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o2y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o2z = tl.zeros([BLOCK_S], dtype=tl.float64)

        for q in range(0, N_QUAD):
            qbase = (offs_f * N_QUAD + q) * 3
            px = tl.load(pts_ptr + qbase + 0, mask=mask_f, other=0.0)[:, None]
            py = tl.load(pts_ptr + qbase + 1, mask=mask_f, other=0.0)[:, None]
            pz = tl.load(pts_ptr + qbase + 2, mask=mask_f, other=10.0)[:, None]
            w0 = tl.load(wts_ptr + qbase + 0, mask=mask_f, other=0.0)[:, None]
            w1 = tl.load(wts_ptr + qbase + 1, mask=mask_f, other=0.0)[:, None]
            w2 = tl.load(wts_ptr + qbase + 2, mask=mask_f, other=0.0)[:, None]

            ax = t0x - px; ay = t0y - py; az = t0z - pz
            bx = t1x - px; by = t1y - py; bz = t1z - pz
            cx = t2x - px; cy = t2y - py; cz = t2z - pz

            L0 = tl.sqrt(ax * ax + ay * ay + az * az)
            L1 = tl.sqrt(bx * bx + by * by + bz * bz)
            L2 = tl.sqrt(cx * cx + cy * cy + cz * cz)

            ab = ax * bx + ay * by + az * bz
            bc = bx * cx + by * cy + bz * cz
            ca = cx * ax + cy * ay + cz * az
            den = L0 * L1 * L2 + ab * L2 + bc * L0 + ca * L1
            bcx = by * cz - bz * cy
            bcy = bz * cx - bx * cz
            bcz = bx * cy - by * cx
            num = ax * bcx + ay * bcy + az * bcz
            D = -two * tl.extra.cuda.libdevice.atan2(num, den) * inv4pi
            h = -(ax * nx + ay * ny + az * nz)

            # Edge 0: (a, b)
            crx = ay * bz - az * by; cry = az * bx - ax * bz; crz = ax * by - ay * bx
            op0 = ab < zero
            p0 = tl.where(op0, (crx * crx + cry * cry + crz * crz) / tl.where(op0, L0 * L1 - ab, one), L0 * L1 + ab)
            gap0 = two * p0 / (L0 + L1 + ll0)
            lg0 = tl.extra.cuda.libdevice.log1p(two * ll0 / tl.where(gap0 > zero, gap0, one))
            gdx = -o0x * lg0; gdy = -o0y * lg0; gdz = -o0z * lg0

            # Edge 1: (b, c)
            op1 = bc < zero
            p1 = tl.where(op1, (bcx * bcx + bcy * bcy + bcz * bcz) / tl.where(op1, L1 * L2 - bc, one), L1 * L2 + bc)
            gap1 = two * p1 / (L1 + L2 + ll1)
            lg1 = tl.extra.cuda.libdevice.log1p(two * ll1 / tl.where(gap1 > zero, gap1, one))
            gdx -= o1x * lg1; gdy -= o1y * lg1; gdz -= o1z * lg1

            # Edge 2: (c, a)
            crx = cy * az - cz * ay; cry = cz * ax - cx * az; crz = cx * ay - cy * ax
            op2 = ca < zero
            p2 = tl.where(op2, (crx * crx + cry * cry + crz * crz) / tl.where(op2, L2 * L0 - ca, one), L2 * L0 + ca)
            gap2 = two * p2 / (L2 + L0 + ll2)
            lg2 = tl.extra.cuda.libdevice.log1p(two * ll2 / tl.where(gap2 > zero, gap2, one))
            gdx -= o2x * lg2; gdy -= o2y * lg2; gdz -= o2z * lg2

            dx = px - ctrx; dy = py - ctry; dz = pz - ctrz
            Mx = dx * D + h * gdx * inv4pi
            My = dy * D + h * gdy * inv4pi
            Mz = dz * D + h * gdz * inv4pi
            D3 = D * one_third
            r0 = D3 + Mx * g0x + My * g0y + Mz * g0z
            r1 = D3 + Mx * g1x + My * g1y + Mz * g1z
            r2 = D3 + Mx * g2x + My * g2y + Mz * g2z
            if SELF_FACES:
                b0v = neg_half * (one_third + dx * g0x + dy * g0y + dz * g0z)
                b1v = neg_half * (one_third + dx * g1x + dy * g1y + dz * g1z)
                b2v = neg_half * (one_third + dx * g2x + dy * g2y + dz * g2z)
                r0 = tl.where(is_self, b0v, r0)
                r1 = tl.where(is_self, b1v, r1)
                r2 = tl.where(is_self, b2v, r2)

            dw0 = tl.sum(tl.where(mask_fs, S00 * r0 + S01 * r1 + S02 * r2, zero), axis=1)
            dw1 = tl.sum(tl.where(mask_fs, S10 * r0 + S11 * r1 + S12 * r2, zero), axis=1)
            dw2 = tl.sum(tl.where(mask_fs, S20 * r0 + S21 * r1 + S22 * r2, zero), axis=1)
            tl.atomic_add(d_wts_ptr + qbase + 0, dw0, mask=mask_f)
            tl.atomic_add(d_wts_ptr + qbase + 1, dw1, mask=mask_f)
            tl.atomic_add(d_wts_ptr + qbase + 2, dw2, mask=mask_f)

            u0 = tl.where(mask_fs, w0 * S00 + w1 * S10 + w2 * S20, zero)
            u1 = tl.where(mask_fs, w0 * S01 + w1 * S11 + w2 * S21, zero)
            u2 = tl.where(mask_fs, w0 * S02 + w1 * S12 + w2 * S22, zero)

            if SELF_FACES:
                un0 = tl.where(is_self, zero, u0)
                un1 = tl.where(is_self, zero, u1)
                un2 = tl.where(is_self, zero, u2)
                us0 = tl.where(is_self, u0, zero)
                us1 = tl.where(is_self, u1, zero)
                us2 = tl.where(is_self, u2, zero)
            else:
                un0 = u0; un1 = u1; un2 = u2
                us0 = zero; us1 = zero; us2 = zero

            dMx = un0 * g0x + un1 * g1x + un2 * g2x
            dMy = un0 * g0y + un1 * g1y + un2 * g2y
            dMz = un0 * g0z + un1 * g1z + un2 * g2z

            acc_g0x += tl.sum(un0 * Mx + neg_half * us0 * dx, axis=0)
            acc_g0y += tl.sum(un0 * My + neg_half * us0 * dy, axis=0)
            acc_g0z += tl.sum(un0 * Mz + neg_half * us0 * dz, axis=0)
            acc_g1x += tl.sum(un1 * Mx + neg_half * us1 * dx, axis=0)
            acc_g1y += tl.sum(un1 * My + neg_half * us1 * dy, axis=0)
            acc_g1z += tl.sum(un1 * Mz + neg_half * us1 * dz, axis=0)
            acc_g2x += tl.sum(un2 * Mx + neg_half * us2 * dx, axis=0)
            acc_g2y += tl.sum(un2 * My + neg_half * us2 * dy, axis=0)
            acc_g2z += tl.sum(un2 * Mz + neg_half * us2 * dz, axis=0)

            d_D = (un0 + un1 + un2) * one_third + (dMx * dx + dMy * dy + dMz * dz)
            d_dxx = dMx * D + neg_half * (us0 * g0x + us1 * g1x + us2 * g2x)
            d_dxy = dMy * D + neg_half * (us0 * g0y + us1 * g1y + us2 * g2y)
            d_dxz = dMz * D + neg_half * (us0 * g0z + us1 * g1z + us2 * g2z)
            d_h = (dMx * gdx + dMy * gdy + dMz * gdz) * inv4pi
            h_inv = h * inv4pi
            d_gdx = dMx * h_inv
            d_gdy = dMy * h_inv
            d_gdz = dMz * h_inv

            # Edge 0 VJP: (a, b)
            (e_ax, e_ay, e_az, e_bx, e_by, e_bz,
             e_L0, e_L1, e_ll0, e_o0x, e_o0y, e_o0z) = _edge_vjp(
                ax, ay, az, bx, by, bz, L0, L1, ab, ll0, o0x, o0y, o0z, d_gdx, d_gdy, d_gdz
            )
            dax = e_ax; day = e_ay; daz = e_az
            dbx = e_bx; dby = e_by; dbz = e_bz
            dL0 = e_L0; dL1 = e_L1
            acc_ll0 += tl.sum(e_ll0, axis=0)
            acc_o0x += tl.sum(e_o0x, axis=0)
            acc_o0y += tl.sum(e_o0y, axis=0)
            acc_o0z += tl.sum(e_o0z, axis=0)

            # Edge 1 VJP: (b, c)
            (e_bx, e_by, e_bz, e_cx, e_cy, e_cz,
             e_L1, e_L2, e_ll1, e_o1x, e_o1y, e_o1z) = _edge_vjp(
                bx, by, bz, cx, cy, cz, L1, L2, bc, ll1, o1x, o1y, o1z, d_gdx, d_gdy, d_gdz
            )
            dbx += e_bx; dby += e_by; dbz += e_bz
            dcx = e_cx; dcy = e_cy; dcz = e_cz
            dL1 += e_L1; dL2 = e_L2
            acc_ll1 += tl.sum(e_ll1, axis=0)
            acc_o1x += tl.sum(e_o1x, axis=0)
            acc_o1y += tl.sum(e_o1y, axis=0)
            acc_o1z += tl.sum(e_o1z, axis=0)

            # Edge 2 VJP: (c, a)
            (e_cx, e_cy, e_cz, e_ax, e_ay, e_az,
             e_L2, e_L0, e_ll2, e_o2x, e_o2y, e_o2z) = _edge_vjp(
                cx, cy, cz, ax, ay, az, L2, L0, ca, ll2, o2x, o2y, o2z, d_gdx, d_gdy, d_gdz
            )
            dcx += e_cx; dcy += e_cy; dcz += e_cz
            dax += e_ax; day += e_ay; daz += e_az
            dL2 += e_L2; dL0 += e_L0
            acc_ll2 += tl.sum(e_ll2, axis=0)
            acc_o2x += tl.sum(e_o2x, axis=0)
            acc_o2y += tl.sum(e_o2y, axis=0)
            acc_o2z += tl.sum(e_o2z, axis=0)

            # h = -(a . n)
            dax -= d_h * nx; day -= d_h * ny; daz -= d_h * nz
            acc_nx += tl.sum(-d_h * ax, axis=0)
            acc_ny += tl.sum(-d_h * ay, axis=0)
            acc_nz += tl.sum(-d_h * az, axis=0)

            # D = -2 * inv4pi * atan2(num, den)
            d_atan = -two * inv4pi * d_D
            r2 = num * num + den * den
            inv_r2 = tl.where(r2 > zero, one / tl.where(r2 > zero, r2, one), zero)
            d_num = d_atan * den * inv_r2
            d_den = -d_atan * num * inv_r2

            dax += d_num * bcx; day += d_num * bcy; daz += d_num * bcz
            dbx += d_num * (cy * az - cz * ay)
            dby += d_num * (cz * ax - cx * az)
            dbz += d_num * (cx * ay - cy * ax)
            dcx += d_num * (ay * bz - az * by)
            dcy += d_num * (az * bx - ax * bz)
            dcz += d_num * (ax * by - ay * bx)

            dL0 += d_den * (L1 * L2 + bc)
            dL1 += d_den * (L0 * L2 + ca)
            dL2 += d_den * (L0 * L1 + ab)
            dab = d_den * L2
            dbc = d_den * L0
            dca = d_den * L1
            dax += dab * bx + dca * cx
            day += dab * by + dca * cy
            daz += dab * bz + dca * cz
            dbx += dab * ax + dbc * cx
            dby += dab * ay + dbc * cy
            dbz += dab * az + dbc * cz
            dcx += dbc * bx + dca * ax
            dcy += dbc * by + dca * ay
            dcz += dbc * bz + dca * az

            # L0, L1, L2 norms
            s0 = dL0 / tl.where(L0 > zero, L0, one)
            s1 = dL1 / tl.where(L1 > zero, L1, one)
            s2 = dL2 / tl.where(L2 > zero, L2, one)
            dax += s0 * ax; day += s0 * ay; daz += s0 * az
            dbx += s1 * bx; dby += s1 * by; dbz += s1 * bz
            dcx += s2 * cx; dcy += s2 * cy; dcz += s2 * cz

            # Target point p and source vertices / centroid
            dpx = tl.sum(d_dxx - dax - dbx - dcx, axis=1)
            dpy = tl.sum(d_dxy - day - dby - dcy, axis=1)
            dpz = tl.sum(d_dxz - daz - dbz - dcz, axis=1)
            tl.atomic_add(d_pts_ptr + qbase + 0, dpx, mask=mask_f)
            tl.atomic_add(d_pts_ptr + qbase + 1, dpy, mask=mask_f)
            tl.atomic_add(d_pts_ptr + qbase + 2, dpz, mask=mask_f)

            acc_t0x += tl.sum(dax, axis=0)
            acc_t0y += tl.sum(day, axis=0)
            acc_t0z += tl.sum(daz, axis=0)
            acc_t1x += tl.sum(dbx, axis=0)
            acc_t1y += tl.sum(dby, axis=0)
            acc_t1z += tl.sum(dbz, axis=0)
            acc_t2x += tl.sum(dcx, axis=0)
            acc_t2y += tl.sum(dcy, axis=0)
            acc_t2z += tl.sum(dcz, axis=0)
            acc_ctrx += tl.sum(-d_dxx, axis=0)
            acc_ctry += tl.sum(-d_dxy, axis=0)
            acc_ctrz += tl.sum(-d_dxz, axis=0)

        sbase = offs_s * 36
        tl.atomic_add(d_src_ptr + sbase + 0, acc_t0x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 1, acc_t0y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 2, acc_t0z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 3, acc_t1x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 4, acc_t1y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 5, acc_t1z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 6, acc_t2x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 7, acc_t2y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 8, acc_t2z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 9, acc_nx, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 10, acc_ny, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 11, acc_nz, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 12, acc_ctrx, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 13, acc_ctry, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 14, acc_ctrz, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 15, acc_g0x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 16, acc_g0y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 17, acc_g0z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 18, acc_g1x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 19, acc_g1y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 20, acc_g1z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 21, acc_g2x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 22, acc_g2y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 23, acc_g2z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 24, acc_ll0, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 25, acc_ll1, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 26, acc_ll2, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 27, acc_o0x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 28, acc_o0y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 29, acc_o0z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 30, acc_o1x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 31, acc_o1y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 32, acc_o1z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 33, acc_o2x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 34, acc_o2y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 35, acc_o2z, mask=mask_s)


    @triton.jit(do_not_specialize=["nf", "S_n", "ncols", "target_face_offset"])
    def _weak_source_bwd_kernel(
        pts_ptr, wts_ptr, td_ptr,
        t0_ptr, t1_ptr, t2_ptr, n_ptr, ll_ptr, out_ptr,
        mat_grad_ptr, sig_ptr,
        d_pts_ptr, d_wts_ptr, d_src_ptr, d_sig_ptr,
        nf, S_n, ncols, target_face_offset,
        N_QUAD: tl.constexpr, SELF_FACES: tl.constexpr,
        BLOCK_F: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_G: tl.constexpr,
    ):
        pid_f = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs_f = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_f = offs_f < nf
        mask_s = offs_s < S_n
        mask_fs = mask_f[:, None] & mask_s[None, :]

        zero = tl.full([1, 1], 0.0, dtype=tl.float64)
        one = tl.full([1, 1], 1.0, dtype=tl.float64)
        two = tl.full([1, 1], 2.0, dtype=tl.float64)
        inv4pi = tl.full([1, 1], 0.07957747154594767, dtype=tl.float64)

        td0 = tl.load(td_ptr + offs_f * 3 + 0, mask=mask_f, other=0)[:, None] * ncols
        td1 = tl.load(td_ptr + offs_f * 3 + 1, mask=mask_f, other=0)[:, None] * ncols
        td2 = tl.load(td_ptr + offs_f * 3 + 2, mask=mask_f, other=0)[:, None] * ncols

        # Contract C_c[f, s] = sum_g mg[td[f, c], g] * sig[s, g]
        C0 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        C1 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        C2 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        for g0 in range(0, ncols, BLOCK_G):
            offs_g = g0 + tl.arange(0, BLOCK_G)
            mask_g = offs_g < ncols
            mask_fg = mask_f[:, None] & mask_g[None, :]
            mask_gs = mask_g[:, None] & mask_s[None, :]
            gw0 = tl.load(mat_grad_ptr + td0 + offs_g[None, :], mask=mask_fg, other=0.0)
            gw1 = tl.load(mat_grad_ptr + td1 + offs_g[None, :], mask=mask_fg, other=0.0)
            gw2 = tl.load(mat_grad_ptr + td2 + offs_g[None, :], mask=mask_fg, other=0.0)
            sig_t = tl.load(sig_ptr + offs_s[None, :] * ncols + offs_g[:, None], mask=mask_gs, other=0.0)
            C0 += tl.dot(gw0, sig_t, input_precision="ieee")
            C1 += tl.dot(gw1, sig_t, input_precision="ieee")
            C2 += tl.dot(gw2, sig_t, input_precision="ieee")

        t0x = tl.load(t0_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        t0y = tl.load(t0_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        t0z = tl.load(t0_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        t1x = tl.load(t1_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
        t1y = tl.load(t1_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        t1z = tl.load(t1_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        t2x = tl.load(t2_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        t2y = tl.load(t2_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
        t2z = tl.load(t2_ptr + offs_s * 3 + 2, mask=mask_s, other=0.0)[None, :]
        nx = tl.load(n_ptr + offs_s * 3 + 0, mask=mask_s, other=0.0)[None, :]
        ny = tl.load(n_ptr + offs_s * 3 + 1, mask=mask_s, other=0.0)[None, :]
        nz = tl.load(n_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
        ll0 = tl.load(ll_ptr + offs_s * 3 + 0, mask=mask_s, other=1.0)[None, :]
        ll1 = tl.load(ll_ptr + offs_s * 3 + 1, mask=mask_s, other=1.0)[None, :]
        ll2 = tl.load(ll_ptr + offs_s * 3 + 2, mask=mask_s, other=1.0)[None, :]
        o0x = tl.load(out_ptr + offs_s * 9 + 0, mask=mask_s, other=0.0)[None, :]
        o0y = tl.load(out_ptr + offs_s * 9 + 1, mask=mask_s, other=0.0)[None, :]
        o0z = tl.load(out_ptr + offs_s * 9 + 2, mask=mask_s, other=0.0)[None, :]
        o1x = tl.load(out_ptr + offs_s * 9 + 3, mask=mask_s, other=0.0)[None, :]
        o1y = tl.load(out_ptr + offs_s * 9 + 4, mask=mask_s, other=0.0)[None, :]
        o1z = tl.load(out_ptr + offs_s * 9 + 5, mask=mask_s, other=0.0)[None, :]
        o2x = tl.load(out_ptr + offs_s * 9 + 6, mask=mask_s, other=0.0)[None, :]
        o2y = tl.load(out_ptr + offs_s * 9 + 7, mask=mask_s, other=0.0)[None, :]
        o2z = tl.load(out_ptr + offs_s * 9 + 8, mask=mask_s, other=0.0)[None, :]

        is_self = (offs_f[:, None] + target_face_offset) == offs_s[None, :]

        Gw0 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        Gw1 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        Gw2 = tl.zeros([BLOCK_F, BLOCK_S], dtype=tl.float64)
        acc_t0x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t0y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t0z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t1x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t1y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t1z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t2x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t2y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_t2z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_nx = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ny = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_nz = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ll0 = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ll1 = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_ll2 = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o0x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o0y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o0z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o1x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o1y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o1z = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o2x = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o2y = tl.zeros([BLOCK_S], dtype=tl.float64)
        acc_o2z = tl.zeros([BLOCK_S], dtype=tl.float64)

        for q in range(0, N_QUAD):
            qbase = (offs_f * N_QUAD + q) * 3
            px = tl.load(pts_ptr + qbase + 0, mask=mask_f, other=0.0)[:, None]
            py = tl.load(pts_ptr + qbase + 1, mask=mask_f, other=0.0)[:, None]
            pz = tl.load(pts_ptr + qbase + 2, mask=mask_f, other=10.0)[:, None]
            w0 = tl.load(wts_ptr + qbase + 0, mask=mask_f, other=0.0)[:, None]
            w1 = tl.load(wts_ptr + qbase + 1, mask=mask_f, other=0.0)[:, None]
            w2 = tl.load(wts_ptr + qbase + 2, mask=mask_f, other=0.0)[:, None]

            ax = t0x - px; ay = t0y - py; az = t0z - pz
            bx = t1x - px; by = t1y - py; bz = t1z - pz
            cx = t2x - px; cy = t2y - py; cz = t2z - pz

            L0 = tl.sqrt(ax * ax + ay * ay + az * az)
            L1 = tl.sqrt(bx * bx + by * by + bz * bz)
            L2 = tl.sqrt(cx * cx + cy * cy + cz * cz)

            ab = ax * bx + ay * by + az * bz
            bc = bx * cx + by * cy + bz * cz
            ca = cx * ax + cy * ay + cz * az
            den = L0 * L1 * L2 + ab * L2 + bc * L0 + ca * L1
            bcx = by * cz - bz * cy
            bcy = bz * cx - bx * cz
            bcz = bx * cy - by * cx
            num = ax * bcx + ay * bcy + az * bcz
            D = -two * tl.extra.cuda.libdevice.atan2(num, den) * inv4pi
            h = -(ax * nx + ay * ny + az * nz)

            # Edge 0: (a, b)
            crx = ay * bz - az * by; cry = az * bx - ax * bz; crz = ax * by - ay * bx
            op0 = ab < zero
            p0 = tl.where(op0, (crx * crx + cry * cry + crz * crz) / tl.where(op0, L0 * L1 - ab, one), L0 * L1 + ab)
            gap0 = two * p0 / (L0 + L1 + ll0)
            lg0 = tl.extra.cuda.libdevice.log1p(two * ll0 / tl.where(gap0 > zero, gap0, one))
            de0 = ax * o0x + ay * o0y + az * o0z

            # Edge 1: (b, c)
            op1 = bc < zero
            p1 = tl.where(op1, (bcx * bcx + bcy * bcy + bcz * bcz) / tl.where(op1, L1 * L2 - bc, one), L1 * L2 + bc)
            gap1 = two * p1 / (L1 + L2 + ll1)
            lg1 = tl.extra.cuda.libdevice.log1p(two * ll1 / tl.where(gap1 > zero, gap1, one))
            de1 = bx * o1x + by * o1y + bz * o1z

            # Edge 2: (c, a)
            crx = cy * az - cz * ay; cry = cz * ax - cx * az; crz = cx * ay - cy * ax
            op2 = ca < zero
            p2 = tl.where(op2, (crx * crx + cry * cry + crz * crz) / tl.where(op2, L2 * L0 - ca, one), L2 * L0 + ca)
            gap2 = two * p2 / (L2 + L0 + ll2)
            lg2 = tl.extra.cuda.libdevice.log1p(two * ll2 / tl.where(gap2 > zero, gap2, one))
            de2 = cx * o2x + cy * o2y + cz * o2z

            edge_sum = de0 * lg0 + de1 * lg1 + de2 * lg2
            hD = h * D
            if SELF_FACES:
                hD = tl.where(is_self, zero, hD)
            G_val = edge_sum * inv4pi - hD
            G_masked = tl.where(mask_fs, G_val, zero)

            dw0 = tl.sum(C0 * G_masked, axis=1)
            dw1 = tl.sum(C1 * G_masked, axis=1)
            dw2 = tl.sum(C2 * G_masked, axis=1)
            tl.atomic_add(d_wts_ptr + qbase + 0, dw0, mask=mask_f)
            tl.atomic_add(d_wts_ptr + qbase + 1, dw1, mask=mask_f)
            tl.atomic_add(d_wts_ptr + qbase + 2, dw2, mask=mask_f)

            Gw0 += w0 * G_masked
            Gw1 += w1 * G_masked
            Gw2 += w2 * G_masked

            u = tl.where(mask_fs, w0 * C0 + w1 * C1 + w2 * C2, zero)
            u_inv = u * inv4pi

            # Edge 0 VJP: (a, b) with d_o = +u_inv * lg0 * a, d_lg = +u_inv * (a . o0), d_a_dir = +u_inv * lg0 * o0
            (e_ax, e_ay, e_az, e_bx, e_by, e_bz,
             e_L0, e_L1, e_ll0, e_o0x, e_o0y, e_o0z) = _edge_vjp(
                ax, ay, az, bx, by, bz, L0, L1, ab, ll0, o0x, o0y, o0z,
                -u_inv * ax, -u_inv * ay, -u_inv * az,
            )
            ulg0 = u_inv * lg0
            dax = e_ax + ulg0 * o0x
            day = e_ay + ulg0 * o0y
            daz = e_az + ulg0 * o0z
            dbx = e_bx; dby = e_by; dbz = e_bz
            dL0 = e_L0; dL1 = e_L1
            acc_ll0 += tl.sum(e_ll0, axis=0)
            acc_o0x += tl.sum(e_o0x, axis=0)
            acc_o0y += tl.sum(e_o0y, axis=0)
            acc_o0z += tl.sum(e_o0z, axis=0)

            # Edge 1 VJP: (b, c)
            (e_bx, e_by, e_bz, e_cx, e_cy, e_cz,
             e_L1, e_L2, e_ll1, e_o1x, e_o1y, e_o1z) = _edge_vjp(
                bx, by, bz, cx, cy, cz, L1, L2, bc, ll1, o1x, o1y, o1z,
                -u_inv * bx, -u_inv * by, -u_inv * bz,
            )
            ulg1 = u_inv * lg1
            dbx += e_bx + ulg1 * o1x
            dby += e_by + ulg1 * o1y
            dbz += e_bz + ulg1 * o1z
            dcx = e_cx; dcy = e_cy; dcz = e_cz
            dL1 += e_L1; dL2 = e_L2
            acc_ll1 += tl.sum(e_ll1, axis=0)
            acc_o1x += tl.sum(e_o1x, axis=0)
            acc_o1y += tl.sum(e_o1y, axis=0)
            acc_o1z += tl.sum(e_o1z, axis=0)

            # Edge 2 VJP: (c, a)
            (e_cx, e_cy, e_cz, e_ax, e_ay, e_az,
             e_L2, e_L0, e_ll2, e_o2x, e_o2y, e_o2z) = _edge_vjp(
                cx, cy, cz, ax, ay, az, L2, L0, ca, ll2, o2x, o2y, o2z,
                -u_inv * cx, -u_inv * cy, -u_inv * cz,
            )
            ulg2 = u_inv * lg2
            dcx += e_cx + ulg2 * o2x
            dcy += e_cy + ulg2 * o2y
            dcz += e_cz + ulg2 * o2z
            dax += e_ax; day += e_ay; daz += e_az
            dL2 += e_L2; dL0 += e_L0
            acc_ll2 += tl.sum(e_ll2, axis=0)
            acc_o2x += tl.sum(e_o2x, axis=0)
            acc_o2y += tl.sum(e_o2y, axis=0)
            acc_o2z += tl.sum(e_o2z, axis=0)

            # -h * D VJP
            u_hd = tl.where(is_self, zero, u) if SELF_FACES else u
            d_h = -u_hd * D
            d_D = -u_hd * h

            # h = -(a . n)
            dax -= d_h * nx; day -= d_h * ny; daz -= d_h * nz
            acc_nx += tl.sum(-d_h * ax, axis=0)
            acc_ny += tl.sum(-d_h * ay, axis=0)
            acc_nz += tl.sum(-d_h * az, axis=0)

            # D = -2 * inv4pi * atan2(num, den)
            d_atan = -two * inv4pi * d_D
            r2 = num * num + den * den
            inv_r2 = tl.where(r2 > zero, one / tl.where(r2 > zero, r2, one), zero)
            d_num = d_atan * den * inv_r2
            d_den = -d_atan * num * inv_r2

            dax += d_num * bcx; day += d_num * bcy; daz += d_num * bcz
            dbx += d_num * (cy * az - cz * ay)
            dby += d_num * (cz * ax - cx * az)
            dbz += d_num * (cx * ay - cy * ax)
            dcx += d_num * (ay * bz - az * by)
            dcy += d_num * (az * bx - ax * bz)
            dcz += d_num * (ax * by - ay * bx)

            dL0 += d_den * (L1 * L2 + bc)
            dL1 += d_den * (L0 * L2 + ca)
            dL2 += d_den * (L0 * L1 + ab)
            dab = d_den * L2
            dbc = d_den * L0
            dca = d_den * L1
            dax += dab * bx + dca * cx
            day += dab * by + dca * cy
            daz += dab * bz + dca * cz
            dbx += dab * ax + dbc * cx
            dby += dab * ay + dbc * cy
            dbz += dab * az + dbc * cz
            dcx += dbc * bx + dca * ax
            dcy += dbc * by + dca * ay
            dcz += dbc * bz + dca * az

            # L0, L1, L2 norms
            s0 = dL0 / tl.where(L0 > zero, L0, one)
            s1 = dL1 / tl.where(L1 > zero, L1, one)
            s2 = dL2 / tl.where(L2 > zero, L2, one)
            dax += s0 * ax; day += s0 * ay; daz += s0 * az
            dbx += s1 * bx; dby += s1 * by; dbz += s1 * bz
            dcx += s2 * cx; dcy += s2 * cy; dcz += s2 * cz

            # Target point p = t_k - r_k (no centroid term)
            dpx = tl.sum(-(dax + dbx + dcx), axis=1)
            dpy = tl.sum(-(day + dby + dcy), axis=1)
            dpz = tl.sum(-(daz + dbz + dcz), axis=1)
            tl.atomic_add(d_pts_ptr + qbase + 0, dpx, mask=mask_f)
            tl.atomic_add(d_pts_ptr + qbase + 1, dpy, mask=mask_f)
            tl.atomic_add(d_pts_ptr + qbase + 2, dpz, mask=mask_f)

            acc_t0x += tl.sum(dax, axis=0)
            acc_t0y += tl.sum(day, axis=0)
            acc_t0z += tl.sum(daz, axis=0)
            acc_t1x += tl.sum(dbx, axis=0)
            acc_t1y += tl.sum(dby, axis=0)
            acc_t1z += tl.sum(dbz, axis=0)
            acc_t2x += tl.sum(dcx, axis=0)
            acc_t2y += tl.sum(dcy, axis=0)
            acc_t2z += tl.sum(dcz, axis=0)

        sbase = offs_s * 24
        tl.atomic_add(d_src_ptr + sbase + 0, acc_t0x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 1, acc_t0y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 2, acc_t0z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 3, acc_t1x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 4, acc_t1y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 5, acc_t1z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 6, acc_t2x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 7, acc_t2y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 8, acc_t2z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 9, acc_nx, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 10, acc_ny, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 11, acc_nz, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 12, acc_ll0, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 13, acc_ll1, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 14, acc_ll2, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 15, acc_o0x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 16, acc_o0y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 17, acc_o0z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 18, acc_o1x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 19, acc_o1y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 20, acc_o1z, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 21, acc_o2x, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 22, acc_o2y, mask=mask_s)
        tl.atomic_add(d_src_ptr + sbase + 23, acc_o2z, mask=mask_s)

        # Accumulate d_sig[s, g] = sum_{f, c} Gw_c[f, s] * mg[td[f, c], g]
        Gw0_t = tl.trans(Gw0)
        Gw1_t = tl.trans(Gw1)
        Gw2_t = tl.trans(Gw2)
        for g0 in range(0, ncols, BLOCK_G):
            offs_g = g0 + tl.arange(0, BLOCK_G)
            mask_g = offs_g < ncols
            mask_fg = mask_f[:, None] & mask_g[None, :]
            mask_sg = mask_s[:, None] & mask_g[None, :]
            gw0 = tl.load(mat_grad_ptr + td0 + offs_g[None, :], mask=mask_fg, other=0.0)
            gw1 = tl.load(mat_grad_ptr + td1 + offs_g[None, :], mask=mask_fg, other=0.0)
            gw2 = tl.load(mat_grad_ptr + td2 + offs_g[None, :], mask=mask_fg, other=0.0)
            ds_tile = (
                tl.dot(Gw0_t, gw0, input_precision="ieee")
                + tl.dot(Gw1_t, gw1, input_precision="ieee")
                + tl.dot(Gw2_t, gw2, input_precision="ieee")
            )
            tl.atomic_add(d_sig_ptr + offs_s[:, None] * ncols + offs_g[None, :], ds_tile, mask=mask_sg)


def _pack_source_invariants(tri, normal, G, ctr, ll, out):
    return (
        tri[:, 0].contiguous(),
        tri[:, 1].contiguous(),
        tri[:, 2].contiguous(),
        normal.contiguous(),
        ctr.contiguous(),
        G.contiguous(),
        ll.contiguous(),
        out.contiguous(),
    )


def triton_weak_doublet_A(inv, points, test_weights, source_dofs, target_dofs,
                          target_size, source_size, *,
                          self_faces=True, target_face_offset=0):
    """Fused FP64 Triton weak doublet assembly for (target_size, source_size) matrix."""
    tri, normal, G, ctr, ll, out = inv
    nf, n_quad = int(points.shape[0]), int(points.shape[1])
    S = int(tri.shape[0])
    A = tri.new_zeros((int(target_size), int(source_size)))
    if nf == 0 or S == 0:
        return A
    t0, t1, t2, n_c, ctr_c, G_c, ll_c, out_c = _pack_source_invariants(tri, normal, G, ctr, ll, out)
    pts_c = points.contiguous()
    wts_c = test_weights.contiguous()  # (nf, n_quad, 3)
    td_c = target_dofs.reshape(nf, 3).contiguous()
    sd_c = source_dofs.reshape(S, 3).contiguous()
    bad = torch.zeros(3, dtype=torch.int32, device=tri.device)
    BLOCK_F, BLOCK_S = 16, 32
    grid = (triton.cdiv(nf, BLOCK_F), triton.cdiv(S, BLOCK_S))
    _weak_doublet_A_kernel[grid](
        pts_c, wts_c, td_c, sd_c,
        t0, t1, t2, n_c, ctr_c, G_c, ll_c, out_c,
        A, bad,
        nf, S, int(source_size), int(target_face_offset),
        N_QUAD=n_quad, SELF_FACES=bool(self_faces),
        BLOCK_F=BLOCK_F, BLOCK_S=BLOCK_S,
    )
    flags = bad.cpu().tolist()
    if flags[1]:
        raise ValueError("Source vertex target")
    if flags[2]:
        raise FloatingPointError("Near-singular edge geometry")
    return A


def triton_weak_doublet_W(inv, points, test_weights, source_dofs, source_basis, target_dofs, ndof):
    """Fused FP64 Triton weak doublet assembly for wake matrix W (ndof, ng)."""
    tri, normal, G, ctr, ll, out = inv
    nf, n_quad = int(points.shape[0]), int(points.shape[1])
    S = int(tri.shape[0])
    ng = int(source_basis.shape[1])
    W = tri.new_zeros((ndof, ng))
    if nf == 0 or S == 0 or ng == 0:
        return W
    t0, t1, t2, n_c, ctr_c, G_c, ll_c, out_c = _pack_source_invariants(tri, normal, G, ctr, ll, out)
    pts_c = points.contiguous()
    wts_c = test_weights.contiguous()
    td_c = target_dofs.reshape(nf, 3).contiguous()
    sd_c = source_dofs.reshape(S, 3).contiguous()
    b0 = source_basis[sd_c[:, 0]].contiguous()
    b1 = source_basis[sd_c[:, 1]].contiguous()
    b2 = source_basis[sd_c[:, 2]].contiguous()
    bad = torch.zeros(3, dtype=torch.int32, device=tri.device)
    BLOCK_F, BLOCK_S, BLOCK_G = 16, 32, 32
    grid = (triton.cdiv(nf, BLOCK_F), triton.cdiv(S, BLOCK_S))
    _weak_doublet_W_kernel[grid](
        pts_c, wts_c, td_c,
        t0, t1, t2, n_c, ctr_c, G_c, ll_c, out_c,
        b0, b1, b2,
        W, bad,
        nf, S, ng,
        N_QUAD=n_quad,
        BLOCK_F=BLOCK_F, BLOCK_S=BLOCK_S, BLOCK_G=BLOCK_G,
    )
    flags = bad.cpu().tolist()
    if flags[1]:
        raise ValueError("Source vertex target")
    if flags[2]:
        raise FloatingPointError("Near-singular edge geometry")
    return W


def triton_doublet_potential(source, targets, density):
    """Fused FP64 Triton doublet potential for off-surface targets (T, 3)."""
    tri = source["tri"]
    T = int(targets.shape[0])
    S = int(tri.shape[0])
    res = targets.new_zeros((T,))
    if T == 0 or S == 0:
        return res
    packed = source.get("_triton_packed")
    if packed is None:
        packed = _pack_source_invariants(
            tri, source["normal"], source["gradients"],
            source["centroid"], source["lengths"], source["outward"],
        )
        source["_triton_packed"] = packed
    t0, t1, t2, n_c, ctr_c, G_c, ll_c, out_c = packed
    X_c = targets.contiguous()
    mu_c = density.contiguous()
    bad = torch.zeros(2, dtype=torch.int32, device=tri.device)
    BLOCK_T, BLOCK_S, CHUNK_S = 32, 32, 256
    grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(S, CHUNK_S))
    _doublet_potential_kernel[grid](
        X_c, t0, t1, t2, n_c, ctr_c, G_c, ll_c, out_c,
        mu_c, res, bad,
        T, S,
        BLOCK_T=BLOCK_T, BLOCK_S=BLOCK_S, CHUNK_S=CHUNK_S,
    )
    flags = bad.cpu().tolist()
    if flags[0]:
        raise ValueError("Source vertex coincides with a target point")
    if flags[1]:
        raise FloatingPointError("Near-singular edge geometry")
    return res


def triton_regularized_area_velocity(points, source_q, weights_q, face_core2, area2, gamma):
    """Fused FP64 Triton Rosenhead-Moore area velocity for legacy Duffy quadrature."""
    B = int(points.shape[0])
    F = int(source_q.shape[0])
    Q = int(source_q.shape[1])
    out = points.new_zeros((B, 3))
    if B == 0 or F == 0:
        return out
    BLOCK_B, BLOCK_F, CHUNK_F = 16, 32, 64
    grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(F, CHUNK_F))
    _reg_area_vel_kernel[grid](
        points.contiguous(), source_q.contiguous(), weights_q.contiguous(),
        face_core2.contiguous(), area2.contiguous(), gamma.contiguous(),
        out, B, F, Q_n=Q,
        BLOCK_B=BLOCK_B, BLOCK_F=BLOCK_F, CHUNK_F=CHUNK_F,
    )
    return out


def triton_weak_doublet_bwd(
    inv, points, test_weights, source_dofs, target_dofs, matrix_grad, *,
    source_basis=None, self_faces=False, target_face_offset=0,
):
    """Fused FP64 Triton backward VJP for weak doublet A or W (with optional source_basis)."""
    tri, normal, G, ctr, ll, out = inv
    nf, n_quad = int(points.shape[0]), int(points.shape[1])
    S = int(tri.shape[0])
    d_pts = points.new_zeros((nf, n_quad, 3))
    d_wts = test_weights.new_zeros((nf, n_quad, 3))
    d_src = tri.new_zeros((S, 36))
    if nf == 0 or S == 0 or int(matrix_grad.shape[1]) == 0:
        return (
            d_src[:, 0:9].reshape(S, 3, 3),
            d_src[:, 9:12],
            d_src[:, 15:24].reshape(S, 3, 3),
            d_src[:, 12:15],
            d_src[:, 24:27],
            d_src[:, 27:36].reshape(S, 3, 3),
            d_pts,
            d_wts,
        )
    t0, t1, t2, n_c, ctr_c, G_c, ll_c, out_c = _pack_source_invariants(
        tri, normal, G, ctr, ll, out
    )
    pts_c = points.contiguous()
    wts_c = test_weights.contiguous()
    td_c = target_dofs.reshape(nf, 3).contiguous()
    sd_c = source_dofs.reshape(S, 3).contiguous()
    mg_c = matrix_grad.contiguous()
    has_basis = source_basis is not None
    if has_basis:
        b0 = source_basis[sd_c[:, 0]].contiguous()
        b1 = source_basis[sd_c[:, 1]].contiguous()
        b2 = source_basis[sd_c[:, 2]].contiguous()
        mat_cols = int(source_basis.shape[1])
    else:
        b0 = b1 = b2 = t0
        mat_cols = int(mg_c.shape[1])
    BLOCK_F, BLOCK_S, BLOCK_G = 16, 32, 32
    grid = (triton.cdiv(nf, BLOCK_F), triton.cdiv(S, BLOCK_S))
    _weak_doublet_bwd_kernel[grid](
        pts_c, wts_c, td_c, sd_c,
        t0, t1, t2, n_c, ctr_c, G_c, ll_c, out_c,
        mg_c, b0, b1, b2,
        d_pts, d_wts, d_src,
        nf, S, mat_cols, int(target_face_offset),
        N_QUAD=n_quad, SELF_FACES=bool(self_faces), HAS_BASIS=has_basis,
        BLOCK_F=BLOCK_F, BLOCK_S=BLOCK_S, BLOCK_G=BLOCK_G,
    )
    return (
        d_src[:, 0:9].reshape(S, 3, 3),
        d_src[:, 9:12],
        d_src[:, 15:24].reshape(S, 3, 3),
        d_src[:, 12:15],
        d_src[:, 24:27],
        d_src[:, 27:36].reshape(S, 3, 3),
        d_pts,
        d_wts,
    )


def triton_weak_source_bwd(
    inv, sigma_mat, points, test_weights, target_dofs, matrix_grad, *,
    self_faces=True, target_face_offset=0,
):
    """Fused FP64 Triton backward VJP for weak single-layer source operator W_soft."""
    tri, normal, G, ctr, ll, out = inv
    nf, n_quad = int(points.shape[0]), int(points.shape[1])
    S = int(tri.shape[0])
    ncols = int(sigma_mat.shape[1])
    d_pts = points.new_zeros((nf, n_quad, 3))
    d_wts = test_weights.new_zeros((nf, n_quad, 3))
    d_src = tri.new_zeros((S, 24))
    d_sig = sigma_mat.new_zeros((S, ncols))
    if nf == 0 or S == 0 or ncols == 0:
        return (
            d_src[:, 0:9].reshape(S, 3, 3),
            d_src[:, 9:12],
            d_src[:, 12:15],
            d_src[:, 15:24].reshape(S, 3, 3),
            d_sig,
            d_pts,
            d_wts,
        )
    t0, t1, t2, n_c, _ctr_c, _G_c, ll_c, out_c = _pack_source_invariants(
        tri, normal, G, ctr, ll, out
    )
    pts_c = points.contiguous()
    wts_c = test_weights.contiguous()
    td_c = target_dofs.reshape(nf, 3).contiguous()
    mg_c = matrix_grad.contiguous()
    sig_c = sigma_mat.contiguous()
    BLOCK_F, BLOCK_S, BLOCK_G = 16, 32, 32
    grid = (triton.cdiv(nf, BLOCK_F), triton.cdiv(S, BLOCK_S))
    _weak_source_bwd_kernel[grid](
        pts_c, wts_c, td_c,
        t0, t1, t2, n_c, ll_c, out_c,
        mg_c, sig_c,
        d_pts, d_wts, d_src, d_sig,
        nf, S, ncols, int(target_face_offset),
        N_QUAD=n_quad, SELF_FACES=bool(self_faces),
        BLOCK_F=BLOCK_F, BLOCK_S=BLOCK_S, BLOCK_G=BLOCK_G,
    )
    return (
        d_src[:, 0:9].reshape(S, 3, 3),
        d_src[:, 9:12],
        d_src[:, 12:15],
        d_src[:, 15:24].reshape(S, 3, 3),
        d_sig,
        d_pts,
        d_wts,
    )
