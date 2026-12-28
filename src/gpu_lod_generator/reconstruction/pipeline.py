"""Stage 4: build the final triangle mesh from merged face rectangles."""

import torch

from ..meshing.face_rects import (
    COL_DIRECTION,
    COL_PLANE,
    COL_U0,
    COL_U1,
    COL_V0,
    COL_V1,
    FaceRects,
    direction_axes,
)
from ..preprocessing.timing import DeviceTimer
from .simplified_mesh import SimplifiedMesh

# Local corner order of a rect quad: (u0,v0), (u1,v0), (u1,v1), (u0,v1).
# With e_u x e_v = e_axis, this order is counter-clockwise seen from +axis,
# so positive faces triangulate directly and negative faces flip.
_TRIANGLES_POSITIVE = ((0, 1, 2), (0, 2, 3))
_TRIANGLES_NEGATIVE = ((0, 2, 1), (0, 3, 2))


class ReconstructionPipeline:
    """Turn face rectangles into a welded triangle mesh in world space."""

    def run(self, face_rects: FaceRects) -> SimplifiedMesh:
        """Reconstruct the simplified mesh from a stage 3 result."""
        timings_ms: dict[str, float] = {}
        device = face_rects.rects.device

        with DeviceTimer("build_quads", timings_ms, device):
            corners, triangles = _build_quads(face_rects.rects)

        with DeviceTimer("weld_vertices", timings_ms, device):
            vertices_grid, faces = _weld(corners, triangles)

        with DeviceTimer("to_world", timings_ms, device):
            vertices = (
                vertices_grid.to(torch.float32) * face_rects.voxel_size
                + face_rects.origin
            )

        return SimplifiedMesh(vertices=vertices, faces=faces, timings_ms=timings_ms)


def _build_quads(rects: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand int32 [R, 6] rects into grid-space quad corners (int32
    [R, 4, 3]) and corner indices into them (int64 [2R, 3])."""
    corner_parts = []
    triangle_parts = []
    quads_so_far = 0

    for direction in range(6):
        rows = rects[rects[:, COL_DIRECTION] == direction]
        R = rows.shape[0]
        if R == 0:
            continue
        axis, sign, u_axis, v_axis = direction_axes(direction)

        # Rect bounds are inclusive voxel indices; corner coordinates in
        # grid space span one further (voxel u covers [u, u+1]).
        u0, v0 = rows[:, COL_U0], rows[:, COL_V0]
        u1, v1 = rows[:, COL_U1] + 1, rows[:, COL_V1] + 1

        corners = torch.empty((R, 4, 3), dtype=torch.int32, device=rects.device)
        corners[:, :, axis] = rows[:, COL_PLANE, None]
        corners[:, :, u_axis] = torch.stack([u0, u1, u1, u0], dim=1)
        corners[:, :, v_axis] = torch.stack([v0, v0, v1, v1], dim=1)
        corner_parts.append(corners)

        pattern = _TRIANGLES_POSITIVE if sign > 0 else _TRIANGLES_NEGATIVE
        local = torch.tensor(pattern, dtype=torch.int64, device=rects.device)
        quad_ids = torch.arange(R, device=rects.device) + quads_so_far
        triangle_parts.append((quad_ids[:, None, None] * 4 + local).reshape(-1, 3))
        quads_so_far += R

    if not corner_parts:
        return (
            torch.zeros((0, 4, 3), dtype=torch.int32, device=rects.device),
            torch.zeros((0, 3), dtype=torch.int64, device=rects.device),
        )
    return torch.cat(corner_parts), torch.cat(triangle_parts)


def _weld(
    corners: torch.Tensor,
    triangles: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge corners with identical grid coordinates (integers, so the weld
    is exact) and re-index the triangles to int32."""
    vertices, inverse = torch.unique(
        corners.reshape(-1, 3),
        dim=0,
        return_inverse=True,
    )
    return vertices, inverse[triangles].to(torch.int32)
