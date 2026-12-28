"""Merged face rectangles produced by stage 3.

Direction convention (shared with reconstruction):
    Direction ``d`` in ``[0, 6)`` encodes ``axis = d // 2`` (0=x, 1=y, 2=z)
    and ``sign = +1`` when ``d`` is even, ``-1`` when odd. The in-plane axes
    ``u = (axis + 1) % 3`` and ``v = (axis + 2) % 3`` are a cyclic
    permutation, so ``e_u x e_v = e_axis``.
"""

from dataclasses import dataclass, field

import torch

# Column indices of FaceRects.rects.
COL_DIRECTION = 0
COL_PLANE = 1
COL_U0 = 2
COL_V0 = 3
COL_U1 = 4
COL_V1 = 5


def direction_axes(direction: int) -> tuple[int, int, int, int]:
    """Decode a direction index into ``(axis, sign, u_axis, v_axis)``."""
    axis = direction // 2
    sign = 1 if direction % 2 == 0 else -1
    return axis, sign, (axis + 1) % 3, (axis + 2) % 3


@dataclass
class FaceRects:
    """Axis-aligned rectangles covering the exposed voxel faces.

    ``rects`` rows are ``(direction, plane, u0, v0, u1, v1)``, int32:
    ``plane`` is the grid-space coordinate of the face plane along the
    direction's axis, the ``u``/``v`` bounds are inclusive voxel indices.
    The total rect area must equal ``n_exposed_faces`` (each exposed face
    covered exactly once).
    """

    rects: torch.Tensor
    n_exposed_faces: int
    grid_resolution: int
    origin: torch.Tensor
    voxel_size: float
    timings_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rects.ndim != 2 or self.rects.shape[1] != 6:
            raise ValueError("rects must have shape [R, 6].")
        if self.rects.dtype != torch.int32:
            raise ValueError("rects must have dtype torch.int32.")

    def total_area(self) -> int:
        """Sum of rect areas, in voxel faces."""
        du = self.rects[:, COL_U1] - self.rects[:, COL_U0] + 1
        dv = self.rects[:, COL_V1] - self.rects[:, COL_V0] + 1
        return int((du.to(torch.int64) * dv.to(torch.int64)).sum())
