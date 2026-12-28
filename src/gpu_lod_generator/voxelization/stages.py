"""Host-side launch wrappers for voxelization strategies."""

import os

import torch

from ..preprocessing.grid_mesh import GridMesh
from .kernels import triangle_centric_kernel


def _validate_voxelization_inputs(
    grid_mesh: GridMesh,
    occupancy_flags: torch.Tensor,
    block_candidates: int,
) -> None:
    """Shared input checks of the triangle-centric launch wrappers."""
    if block_candidates <= 0 or block_candidates & (block_candidates - 1):
        raise ValueError("block_candidates must be a positive power of two.")
    if occupancy_flags.dtype != torch.int32:
        raise ValueError("occupancy_flags must have dtype torch.int32.")
    if occupancy_flags.device != grid_mesh.vertices_grid.device:
        raise ValueError("occupancy_flags and GridMesh must use the same device.")
    if not occupancy_flags.is_contiguous():
        raise ValueError("occupancy_flags must be contiguous.")
    if occupancy_flags.shape != (grid_mesh.grid_resolution,) * 3:
        raise ValueError("occupancy_flags must have shape [N, N, N].")


def voxelize_triangle_centric(
    grid_mesh: GridMesh,
    occupancy_flags: torch.Tensor,
    block_candidates: int,
) -> None:
    """Mark triangle-intersected voxels using triangle-centric traversal.

    The kernel traverses each triangle's ``tri_min``/``tri_max`` bounds,
    apply the triangle-cube SAT test, and atomically mark intersections in an
    int32 scratch grid.
    """
    _validate_voxelization_inputs(grid_mesh, occupancy_flags, block_candidates)

    triangle_count = grid_mesh.faces.shape[0]
    if triangle_count == 0:
        return

    if (
        grid_mesh.vertices_grid.device.type == "cpu"
        and os.environ.get("TRITON_INTERPRET") != "1"
    ):
        raise RuntimeError(
            "CPU voxelization requires Triton's interpreter; set "
            "TRITON_INTERPRET=1."
        )

    vertices_grid = grid_mesh.vertices_grid.contiguous()
    faces = grid_mesh.faces.contiguous()
    tri_min = grid_mesh.tri_min.contiguous()
    tri_max = grid_mesh.tri_max.contiguous()

    triangle_centric_kernel[(triangle_count,)](
        vertices_grid,
        faces,
        tri_min,
        tri_max,
        occupancy_flags,
        N=grid_mesh.grid_resolution,
        BLOCK_CANDIDATES=block_candidates,
        EPS=1.0e-6,
    )


def voxelize_triangle_centric_cutile(
    grid_mesh: GridMesh,
    occupancy_flags: torch.Tensor,
    block_candidates: int,
) -> None:
    """cuTile version of :func:`voxelize_triangle_centric`.

    The kernel has no internal chunk loop, so the launch grid is 2D over
    ``(triangles, chunks)`` and needs the largest candidate count up front
    (one device-to-host sync).
    """
    import cuda.tile as ct

    from .kernels.triangle_centric_cutile import (
        triangle_centric_kernel as cutile_kernel,
    )

    _validate_voxelization_inputs(grid_mesh, occupancy_flags, block_candidates)
    if grid_mesh.vertices_grid.device.type != "cuda":
        raise RuntimeError("The cuTile backend requires a CUDA device.")

    triangle_count = grid_mesh.faces.shape[0]
    if triangle_count == 0:
        return

    max_candidates = int(grid_mesh.n_candidates.max())
    grid = (triangle_count, ct.cdiv(max_candidates, block_candidates), 1)

    ct.launch(
        torch.cuda.current_stream(),
        grid,
        cutile_kernel,
        (
            grid_mesh.vertices_grid.contiguous(),
            grid_mesh.faces.contiguous(),
            grid_mesh.tri_min.contiguous(),
            grid_mesh.tri_max.contiguous(),
            occupancy_flags,
            grid_mesh.grid_resolution,
            block_candidates,
            1.0e-6,
        ),
    )


def voxelize_voxel_centric(
    grid_mesh: GridMesh,
    occupancy: torch.Tensor,
    block_voxel: int,
) -> None:
    """Mark surface voxels using voxel-centric traversal.

    The kernel needs a voxel-to-triangle candidate lookup before applying the
    triangle-cube SAT test.
    """
    raise NotImplementedError(
        "Voxel-centric candidate lookup and SAT kernel have not been implemented."
    )
