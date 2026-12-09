"""INT2/INT3-grid linear layers in the .lbt container ("bit-plane grid", see docs/bitplane_spec.md).

  W_hat[r, c] = gs[r, c // G] * sum_p 2^(P-2-p) * (2*bit_p[r, c] - 1)          p = 0..P-1, P in {2, 3, 4}
  level index j = sum_p bit_p * 2^(P-1-p),  q = j - (2^P - 1)/2   (INT3: +-0.5 +-1.5 +-2.5 +-3.5, INT2: +-0.5 +-1.5)

Planes are stored TILE-MAJOR: tile t covers columns [128t, 128t+128); each tile is an ordinary LUT8 matrix of shape
[rows, 128] (lbt_format.pack_lut8), tiles concatenated in column order. G = 128 (one f16 scale per row and 128-column tile)
or G = 0 (one scale per row; gs has shape [rows, 1]).
"""
from __future__ import annotations

from typing import List

import numpy as np

import lbt_format as lbt

TILE = 128


def plane_weight(p: int, P: int) -> float:
    return 2.0 ** (P - 2 - p)


def levels_to_planes(j: np.ndarray, P: int) -> List[np.ndarray]:
    """integer level index [rows, cols] in [0, 2^P) -> P bool planes (True = +1)."""
    j = np.asarray(j)
    return [((j >> (P - 1 - p)) & 1).astype(bool) for p in range(P)]


def planes_to_q(planes: List[np.ndarray]) -> np.ndarray:
    P = len(planes)
    return sum(plane_weight(p, P) * (2.0 * planes[p].astype(np.float32) - 1.0) for p in range(P)).astype(np.float32)


def grid_dequant(planes: List[np.ndarray], gs: np.ndarray, group: int) -> np.ndarray:
    q = planes_to_q(planes)
    rows, cols = q.shape
    g = np.asarray(gs, dtype=np.float32)
    if group in (0, None):
        return q * g[:, :1]
    assert cols % group == 0 and g.shape == (rows, cols // group), (g.shape, rows, cols, group)
    return q * np.repeat(g, group, axis=1)


def pack_tilemajor(b: np.ndarray) -> np.ndarray:
    """bool [rows, cols] (cols % 128 == 0) -> flat uint8, tile-major LUT8."""
    rows, cols = b.shape
    assert cols % TILE == 0, "grid layers need in_features % 128 == 0"
    return np.concatenate([lbt.pack_lut8(b[:, t * TILE:(t + 1) * TILE]) for t in range(cols // TILE)])


def unpack_tilemajor(flat: np.ndarray, rows: int, cols: int) -> np.ndarray:
    per = lbt.pad_rows(rows) // lbt.ROW_BLOCK * (TILE // 8) * lbt.ROW_BLOCK      # bytes per tile
    return np.concatenate([lbt.unpack_lut8(flat[t * per:(t + 1) * per], rows, TILE) for t in range(cols // TILE)], axis=1)


def add_grid_linear(w: "lbt.LbtWriter", base: str, planes: List[np.ndarray], gs: np.ndarray, group: int = TILE):
    rows, cols = planes[0].shape
    assert len(planes) in (2, 3, 4) and all(p.shape == (rows, cols) for p in planes)
    ng = 1 if group in (0, None) else cols // group
    assert gs.shape == (rows, ng), (gs.shape, rows, ng)
    for p, b in enumerate(planes):
        w.add_tensor(f"{base}.gp{p}_lut", pack_tilemajor(b), lbt.LUT8, (rows, cols))
    w.add_tensor(f"{base}.gs", np.asarray(gs, dtype=np.float16), lbt.F16, (rows, ng))


def read_grid_linear(rd: "lbt.LbtReader", base: str, group: int = TILE):
    """-> (planes, gs f32, dequantised W f32) from an open LbtReader."""
    planes, p = [], 0
    while f"{base}.gp{p}_lut" in rd.entries:
        e = rd.entries[f"{base}.gp{p}_lut"]
        planes.append(unpack_tilemajor(rd.raw(f"{base}.gp{p}_lut"), e.shape[0], e.shape[1]))
        p += 1
    gs = rd.tensor(f"{base}.gs").astype(np.float32)
    return planes, gs, grid_dequant(planes, gs, group)


if __name__ == "__main__":  # self-check
    import os, sys, tempfile
    sys.path.insert(0, os.path.dirname(__file__))
    rng = np.random.default_rng(0)
    for P, rows, cols, group in ((3, 96, 384, 128), (2, 64, 256, 128), (3, 70, 256, 0), (4, 80, 256, 128), (4, 70, 256, 0)):
        j = rng.integers(0, 2 ** P, size=(rows, cols))
        planes = levels_to_planes(j, P)
        gs = rng.random((rows, 1 if group == 0 else cols // group)).astype(np.float16) + 0.1
        w = lbt.LbtWriter()
        add_grid_linear(w, "blk.0.q", planes, gs, group)
        path = os.path.join(tempfile.mkdtemp(), "t.lbt")
        w.write(path)
        rd = lbt.LbtReader(path)
        pl, g2, W = read_grid_linear(rd, "blk.0.q", group)
        assert all((a == b).all() for a, b in zip(planes, pl)) and np.allclose(g2, gs.astype(np.float32))
        q = j - (2 ** P - 1) / 2
        ref = q * (np.repeat(gs.astype(np.float32), group, axis=1) if group else gs.astype(np.float32))
        assert np.allclose(W, ref), "dequant mismatch"
    print("grid_lbt self-check OK")
