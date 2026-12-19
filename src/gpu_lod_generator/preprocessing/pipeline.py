"""Preprocessing pipeline: orchestrates loading, GPU stages and timing."""

import time

import torch

from .loader import MeshLoader
from .grid_mesh import GridMesh
from .stages import (
    compute_bounding_box,
    compute_grid_params,
    compute_triangle_bboxes,
    count_candidates,
    normalize_vertices,
)
from .timing import GpuTimer


def _check_power_of_two(name: str, value: int) -> None:
    """Raise ValueError unless ``value`` is a positive power of two."""
    if value <= 0 or value & (value - 1):
        raise ValueError(f"{name} must be a positive power of two.")


class PreprocessingPipeline:
    """Loads, cleans and preprocesses meshes on the GPU using Triton.

    Pipeline:
        1. CPU loading and cleaning.
        2. Host-to-device transfer.
        3. Global bounding box.
        4. Grid parameters (origin, voxel size).
        5. Vertex normalization to grid space.
        6. Per-triangle voxel bounding boxes.
        7. Candidate voxel count per triangle.

    Block sizes are configurable to benchmark different configurations.
    """

    def __init__(
        self,
        N: int = 128,
        block: int = 256,
        block_tri: int = 128,
    ):
        """Create a pipeline.

        Args:
            N: Grid resolution (>= 5).
            block: Vertices per Triton program (power of two).
            block_tri: Triangles per Triton program (power of two).

        Raises:
            ValueError: If ``N`` or a block size is invalid.
        """
        if N < 5:
            raise ValueError("Grid resolution must be at least 5.")

        _check_power_of_two("block", block)
        _check_power_of_two("block_tri", block_tri)

        self.N = N
        self.block = block
        self.block_tri = block_tri

        self.loader = MeshLoader()

    def run(self, path: str) -> GridMesh:
        """Run the full preprocessing pipeline on a mesh file.

        The first call includes Triton compilation: warm up before measuring.

        Args:
            path: Path to the input mesh file.

        Returns:
            GPU tensors, grid parameters, candidate counts, cleaning
            statistics and per-stage timings.

        Raises:
            RuntimeError: If CUDA is not available.
            ValueError: If the input mesh is invalid.
        """
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        timings: dict[str, float] = {}

        # 1. Load and clean on CPU
        t0 = time.perf_counter()

        mesh_data = self.loader.load(path)

        timings["load_clean_cpu"] = (
            time.perf_counter() - t0
        ) * 1e3

        # 2. Transfer to GPU
        with GpuTimer("transfer_h2d", timings):
            vertices = torch.as_tensor(
                mesh_data.vertices,
                dtype=torch.float32,
                device="cuda",
            ).contiguous()

            faces = torch.as_tensor(
                mesh_data.faces,
                dtype=torch.int32,
                device="cuda",
            ).contiguous()

        # 3. Global bounding box
        with GpuTimer("bbox", timings):
            bmin, bmax = compute_bounding_box(vertices, self.block)

        # 4. Grid parameters
        with GpuTimer("grid_params", timings):
            origin, voxel_size = compute_grid_params(bmin, bmax, self.N)

        # 5. Normalize vertices to grid space
        with GpuTimer("normalize", timings):
            vertices_grid = normalize_vertices(
                vertices,
                origin,
                voxel_size,
                self.block,
            )

        # 6. Triangle bounding boxes
        with GpuTimer("triangle_bbox", timings):
            tri_min, tri_max = compute_triangle_bboxes(
                vertices_grid,
                faces,
                self.N,
                self.block_tri,
            )

        # 7. Candidate voxels per triangle
        with GpuTimer("n_candidates", timings):
            n_candidates = count_candidates(tri_min, tri_max)

        return GridMesh(
            vertices_grid=vertices_grid,
            faces=faces,
            grid_resolution=self.N,
            origin=origin,
            voxel_size=voxel_size.item(),
            tri_min=tri_min,
            tri_max=tri_max,
            n_candidates=n_candidates,
            load_stats=mesh_data.stats,
            timings_ms=timings,
        )


def preprocess_mesh(
    path: str,
    N: int = 128,
    block: int = 256,
    block_tri: int = 128,
) -> GridMesh:
    """Shortcut for ``PreprocessingPipeline(N, block, block_tri).run(path)``.

    Args:
        path: Path to the input mesh file.
        N: Grid resolution (>= 5).
        block: Vertices per Triton program (power of two).
        block_tri: Triangles per Triton program (power of two).

    Returns:
        The preprocessing result.
    """
    pipeline = PreprocessingPipeline(
        N=N,
        block=block,
        block_tri=block_tri,
    )

    return pipeline.run(path)
