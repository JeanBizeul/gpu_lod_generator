"""Host-side wrappers: allocate outputs and launch one stage each.

Each function maps to one step of the preprocessing pipeline. GPU device code
lives in ``kernels/``; CPU inputs use equivalent PyTorch operations.
"""

import torch
import triton

from .kernels import (
    bbox_final_kernel,
    bbox_partial_kernel,
    grid_params_kernel,
    normalize_vertices_kernel,
    triangle_bbox_kernel,
)


def compute_bounding_box(
    vertices: torch.Tensor,
    block: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the global bounding box with a two-pass reduction.

    Args:
        vertices: Vertices, float32 [V, 3].
        block: Vertices per Triton program (power of two).

    Returns:
        ``(bmin, bmax)``, both float32 [3] on the input device.
    """
    if vertices.device.type == "cpu":
        return vertices.amin(dim=0), vertices.amax(dim=0)

    V = vertices.shape[0]

    num_blocks = triton.cdiv(V, block)

    partial_min = torch.empty(
        (num_blocks, 3),
        dtype=torch.float32,
        device=vertices.device,
    )

    partial_max = torch.empty_like(partial_min)

    bmin = torch.empty(
        (3,),
        dtype=torch.float32,
        device=vertices.device,
    )

    bmax = torch.empty_like(bmin)

    # Pass 1: one partial box per block of vertices.
    bbox_partial_kernel[(num_blocks,)](
        vertices,
        partial_min,
        partial_max,
        V,
        BLOCK=block,  # type: ignore
    )

    block_partial = triton.next_power_of_2(num_blocks)

    # Pass 2: one program per axis reduces the partial boxes.
    bbox_final_kernel[(3,)](
        partial_min,
        partial_max,
        bmin,
        bmax,
        num_blocks,
        BLOCK_PARTIAL=block_partial,  # type: ignore
    )

    return bmin, bmax


def compute_grid_params(
    bmin: torch.Tensor,
    bmax: torch.Tensor,
    N: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the grid origin and voxel size from the bounding box.

    Args:
        bmin: Global minimum, float32 [3].
        bmax: Global maximum, float32 [3].
        N: Grid resolution (>= 5).

    Returns:
        ``(origin, voxel_size)``: float32 [3] and a float32 scalar tensor.
    """
    if bmin.device.type == "cpu":
        voxel_size = (bmax - bmin).amax() / (N - 4)
        origin = bmin - 2.0 * voxel_size
        return origin, voxel_size

    origin = torch.empty(
        (3,),
        dtype=torch.float32,
        device=bmin.device,
    )

    voxel_size = torch.empty(
        (),
        dtype=torch.float32,
        device=bmin.device,
    )

    grid_params_kernel[(1,)](
        bmin,
        bmax,
        origin,
        voxel_size,
        N=N,  # type: ignore
    )

    return origin, voxel_size


def normalize_vertices(
    vertices: torch.Tensor,
    origin: torch.Tensor,
    voxel_size: torch.Tensor,
    block: int,
) -> torch.Tensor:
    """Convert vertices from world space to grid space.

    Args:
        vertices: Vertices in world space, float32 [V, 3].
        origin: Grid origin, float32 [3].
        voxel_size: Voxel size, float32 scalar tensor.
        block: Vertices per Triton program (power of two).

    Returns:
        Vertices in grid space, float32 [V, 3].
    """
    if vertices.device.type == "cpu":
        return (vertices - origin) / voxel_size

    V = vertices.shape[0]

    vertices_grid = torch.empty_like(vertices)

    normalize_vertices_kernel[(triton.cdiv(V, block),)](
        vertices,
        vertices_grid,
        origin,
        voxel_size,
        V,
        BLOCK=block,  # type: ignore
    )

    return vertices_grid


def compute_triangle_bboxes(
    vertices_grid: torch.Tensor,
    faces: torch.Tensor,
    N: int,
    block: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the inclusive voxel bounding box of every triangle.

    Args:
        vertices_grid: Vertices in grid space, float32 [V, 3].
        faces: Triangle vertex indices, int32 [F, 3].
        N: Grid resolution.
        block: Triangles per Triton program (power of two).

    Returns:
        ``(tri_min, tri_max)``, both int32 [F, 3].
    """
    if faces.device.type == "cpu":
        triangles = vertices_grid[faces.to(torch.int64)]
        tri_min = (torch.ceil(triangles.amin(dim=1)) - 1).to(torch.int32)
        tri_max = torch.floor(triangles.amax(dim=1)).to(torch.int32)
        return tri_min.clamp_(0, N - 1), tri_max.clamp_(0, N - 1)

    F = faces.shape[0]

    tri_min = torch.empty(
        (F, 3),
        dtype=torch.int32,
        device=faces.device,
    )

    tri_max = torch.empty_like(tri_min)

    triangle_bbox_kernel[(triton.cdiv(F, block),)](
        vertices_grid,
        faces,
        tri_min,
        tri_max,
        F,
        N=N,  # type: ignore
        BLOCK=block,  # type: ignore
    )

    return tri_min, tri_max


def count_candidates(
    tri_min: torch.Tensor,
    tri_max: torch.Tensor,
) -> torch.Tensor:
    """Count the voxels inside each triangle's bounding box.

    Large values flag triangles that cause load imbalance in the
    triangle-centric voxelization.

    Args:
        tri_min: Minimum voxel indices, int32 [F, 3].
        tri_max: Maximum voxel indices, int32 [F, 3].

    Returns:
        Candidate voxel counts, int64 [F].
    """
    return (
        (tri_max - tri_min + 1)
        .to(torch.int64)
        .prod(dim=1)
    )
