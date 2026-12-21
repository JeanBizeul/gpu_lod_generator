"""Output container of the preprocessing stage (the interface for later stages)."""

from dataclasses import dataclass, field

import torch


@dataclass
class GridMesh:
    """Mesh placed in the voxel grid (output of preprocessing).

    Grid convention:
        Voxel ``(i, j, k)`` is the cube ``[i, i+1]^3`` in grid space.
        The mesh occupies [2, N-2] on its largest axis, so voxels 0 and N-1
        are guaranteed empty.
        World position: ``world = grid * voxel_size + origin``.
        Tensors reside on the device selected for preprocessing.

    Attributes:
        vertices_grid: Vertices in grid space, float32 [V, 3].
        faces: Triangle vertex indices, int32 [F, 3].
        grid_resolution: Grid resolution N.
        origin: Grid origin in world space, float32 [3].
        voxel_size: Size of one (cubic) voxel in world space.
        tri_min: Inclusive minimum voxel index of each triangle, int32 [F, 3].
        tri_max: Inclusive maximum voxel index of each triangle, int32 [F, 3].
        n_candidates: Voxels in each triangle's bbox (load-balancing info),
            int64 [F].
        load_stats: CPU cleaning statistics.
        timings_ms: Time per preprocessing stage, in milliseconds.
    """

    vertices_grid: torch.Tensor
    faces: torch.Tensor

    grid_resolution: int
    origin: torch.Tensor
    voxel_size: float

    tri_min: torch.Tensor
    tri_max: torch.Tensor
    n_candidates: torch.Tensor

    load_stats: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)
