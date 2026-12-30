"""Stage 2 orchestration for surface voxelization."""

import torch

from ..preprocessing.grid_mesh import GridMesh
from ..preprocessing.timing import DeviceTimer
from .stages import (
    voxelize_triangle_centric,
    voxelize_triangle_centric_cutile,
    voxelize_voxel_centric,
)
from .voxel_grid import VoxelGrid, VoxelizationMethod


class VoxelizationPipeline:
    """Turn preprocessed triangle data into a surface occupancy grid.

    Triangle-centric traversal is implemented. The method selector reserves
    the shared interface for the planned voxel-centric alternative.
    """

    def __init__(
        self,
        method: VoxelizationMethod = "triangle-centric",
        block_tri: int = 128,
        block_voxel: int = 128,
        backend: str = "triton",
    ):
        """Create a voxelizer.

        Args:
            method: Traversal strategy to use.
            block_tri: Candidate triangles per voxel-centric program.
            block_voxel: Candidate voxels per triangle-centric program.
            backend: Tile programming model, ``"triton"`` or ``"cutile"``.

        Raises:
            ValueError: If the strategy, backend or a block size is invalid.
        """
        if method not in {"triangle-centric", "voxel-centric"}:
            raise ValueError(
                "method must be 'triangle-centric' or 'voxel-centric'."
            )
        if backend not in {"triton", "cutile"}:
            raise ValueError("backend must be 'triton' or 'cutile'.")
        self._check_block_size("block_tri", block_tri)
        self._check_block_size("block_voxel", block_voxel)

        self.method = method
        self.block_tri = block_tri
        self.block_voxel = block_voxel
        self.backend = backend

    @staticmethod
    def _check_block_size(name: str, value: int) -> None:
        if value <= 0 or value & (value - 1):
            raise ValueError(f"{name} must be a positive power of two.")

    def run(self, grid_mesh: GridMesh) -> VoxelGrid:
        """Voxelize the surface represented by a preprocessing result.

        Args:
            grid_mesh: Normalized mesh and per-triangle voxel bounds from
                stage 1.

        Returns:
            A boolean occupancy grid and the transform needed by later stages.

        Raises:
            NotImplementedError: If the selected strategy is not implemented.
            ValueError: If stage 1 tensors have incompatible shapes/devices.
        """
        self._validate_input(grid_mesh)
        resolution = grid_mesh.grid_resolution
        timings_ms: dict[str, float] = {}

        with DeviceTimer(
            "voxelize",
            timings_ms,
            grid_mesh.vertices_grid.device,
        ):
            if self.method == "triangle-centric":
                occupancy_flags = torch.zeros(
                    (resolution, resolution, resolution),
                    dtype=torch.int32,
                    device=grid_mesh.vertices_grid.device,
                )
                voxelize = (
                    voxelize_triangle_centric
                    if self.backend == "triton"
                    else voxelize_triangle_centric_cutile
                )
                voxelize(
                    grid_mesh,
                    occupancy_flags,
                    block_candidates=self.block_voxel,
                )
                occupancy = occupancy_flags != 0
            else:
                occupancy = torch.zeros(
                    (resolution, resolution, resolution),
                    dtype=torch.bool,
                    device=grid_mesh.vertices_grid.device,
                )
                voxelize_voxel_centric(
                    grid_mesh,
                    occupancy,
                    block_voxel=self.block_voxel,
                )

        return VoxelGrid(
            occupancy=occupancy,
            grid_resolution=resolution,
            origin=grid_mesh.origin,
            voxel_size=grid_mesh.voxel_size,
            method=self.method,
            timings_ms=timings_ms,
        )

    @staticmethod
    def _validate_input(grid_mesh: GridMesh) -> None:
        resolution = grid_mesh.grid_resolution
        if resolution <= 0:
            raise ValueError("grid_resolution must be positive.")
        if grid_mesh.vertices_grid.ndim != 2 or grid_mesh.vertices_grid.shape[1] != 3:
            raise ValueError("vertices_grid must have shape [V, 3].")
        if grid_mesh.faces.ndim != 2 or grid_mesh.faces.shape[1] != 3:
            raise ValueError("faces must have shape [F, 3].")
        if grid_mesh.tri_min.shape != grid_mesh.faces.shape:
            raise ValueError("tri_min must have the same shape as faces.")
        if grid_mesh.tri_max.shape != grid_mesh.faces.shape:
            raise ValueError("tri_max must have the same shape as faces.")

        device = grid_mesh.vertices_grid.device
        tensors = (
            grid_mesh.faces,
            grid_mesh.tri_min,
            grid_mesh.tri_max,
            grid_mesh.origin,
        )
        if any(tensor.device != device for tensor in tensors):
            raise ValueError("All GridMesh tensors must be on the same device.")


def voxelize(
    grid_mesh: GridMesh,
    method: VoxelizationMethod = "triangle-centric",
    block_tri: int = 128,
    block_voxel: int = 128,
) -> VoxelGrid:
    """Convenience wrapper for :class:`VoxelizationPipeline`."""
    pipeline = VoxelizationPipeline(
        method=method,
        block_tri=block_tri,
        block_voxel=block_voxel,
    )
    return pipeline.run(grid_mesh)
