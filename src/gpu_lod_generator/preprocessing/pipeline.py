"""Preprocessing pipeline: orchestrates loading, compute stages and timing."""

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
from .timing import DeviceTimer


def _check_power_of_two(name: str, value: int) -> None:
    """Raise ValueError unless ``value`` is a positive power of two."""
    if value <= 0 or value & (value - 1):
        raise ValueError(f"{name} must be a positive power of two.")


class PreprocessingPipeline:
    """Loads, cleans and preprocesses meshes on a GPU or CPU.

    Pipeline:
        1. CPU loading and cleaning.
        2. Input tensor preparation on the selected device.
        3. Global bounding box.
        4. Grid parameters (origin, voxel size).
        5. Vertex normalization to grid space.
        6. Per-triangle voxel bounding boxes.
        7. Candidate voxel count per triangle.

    CUDA devices use Triton kernels. CPU execution uses PyTorch operations.
    Block sizes are configurable to benchmark different configurations.
    """

    def __init__(
        self,
        N: int = 128,
        block: int = 256,
        block_tri: int = 128,
        device: str = "auto",
    ):
        """Create a pipeline.

        Args:
            N: Grid resolution (>= 5).
            block: Vertices per Triton program (power of two).
            block_tri: Triangles per Triton program (power of two).
            device: ``"cuda"``, ``"cpu"``, or ``"auto"`` (prefer CUDA).

        Raises:
            ValueError: If ``N`` or a block size is invalid.
            RuntimeError: If CUDA is requested but unavailable.
        """
        if N < 5:
            raise ValueError("Grid resolution must be at least 5.")

        _check_power_of_two("block", block)
        _check_power_of_two("block_tri", block_tri)

        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        self.N = N
        self.block = block
        self.block_tri = block_tri
        self.device = torch.device(device)

        self.loader = MeshLoader()

    def run(self, path: str) -> GridMesh:
        """Run the full preprocessing pipeline on a mesh file.

        The first call includes Triton compilation: warm up before measuring.

        Args:
            path: Path to the input mesh file.

        Returns:
            Tensors on the selected device, grid parameters, candidate
            counts, cleaning statistics and per-stage timings.

        Raises:
            ValueError: If the input mesh is invalid.
        """
        timings: dict[str, float] = {}

        # 1. Load and clean on CPU
        t0 = time.perf_counter()

        mesh_data = self.loader.load(path)

        timings["load_clean_cpu"] = (
            time.perf_counter() - t0
        ) * 1e3

        # 2. Prepare tensors on the selected device.
        preparation_timing = (
            "transfer_h2d" if self.device.type == "cuda" else "prepare_cpu"
        )
        with DeviceTimer(preparation_timing, timings, self.device):
            vertices = torch.as_tensor(
                mesh_data.vertices,
                dtype=torch.float32,
                device=self.device,
            ).contiguous()

            faces = torch.as_tensor(
                mesh_data.faces,
                dtype=torch.int32,
                device=self.device,
            ).contiguous()

        # 3. Global bounding box
        with DeviceTimer("bbox", timings, self.device):
            bmin, bmax = compute_bounding_box(vertices, self.block)

        # 4. Grid parameters
        with DeviceTimer("grid_params", timings, self.device):
            origin, voxel_size = compute_grid_params(bmin, bmax, self.N)

        # 5. Normalize vertices to grid space
        with DeviceTimer("normalize", timings, self.device):
            vertices_grid = normalize_vertices(
                vertices,
                origin,
                voxel_size,
                self.block,
            )

        # 6. Triangle bounding boxes
        with DeviceTimer("triangle_bbox", timings, self.device):
            tri_min, tri_max = compute_triangle_bboxes(
                vertices_grid,
                faces,
                self.N,
                self.block_tri,
            )

        # 7. Candidate voxels per triangle
        with DeviceTimer("n_candidates", timings, self.device):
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
    device: str = "auto",
) -> GridMesh:
    """Shortcut for ``PreprocessingPipeline(N, block, block_tri).run(path)``.

    Args:
        path: Path to the input mesh file.
        N: Grid resolution (>= 5).
        block: Vertices per Triton program (power of two).
        block_tri: Triangles per Triton program (power of two).
        device: ``"cuda"``, ``"cpu"``, or ``"auto"`` (prefer CUDA).

    Returns:
        The preprocessing result.
    """
    pipeline = PreprocessingPipeline(
        N=N,
        block=block,
        block_tri=block_tri,
        device=device,
    )

    return pipeline.run(path)
