"""cuTile backend tests. The kernels only run on CUDA (no interpreter)."""

import pytest
import torch

from gpu_lod_generator.meshing import MeshingPipeline
from gpu_lod_generator.meshing.stages import (
    _exposed_faces_torch,
    compute_exposed_faces_cutile,
)
from gpu_lod_generator.voxelization import VoxelizationPipeline

cuda_only = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="cuTile requires CUDA.",
)


def test_pipelines_reject_unknown_backend():
    with pytest.raises(ValueError, match="backend must be"):
        VoxelizationPipeline(backend="cuda-c")
    with pytest.raises(ValueError, match="backend must be"):
        MeshingPipeline(backend="cuda-c")


def test_cutile_stencil_rejects_cpu_tensors():
    occupancy = torch.zeros((4, 4, 4), dtype=torch.bool)
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        compute_exposed_faces_cutile(occupancy, block=64)


@cuda_only
def test_cutile_stencil_matches_torch():
    torch.manual_seed(3)
    occupancy = (torch.rand((8, 8, 8)) < 0.4).cuda()

    from_cutile = compute_exposed_faces_cutile(occupancy, block=64)
    expected = _exposed_faces_torch(occupancy)

    assert torch.equal(from_cutile, expected)


@cuda_only
def test_cutile_voxelization_matches_triton():
    # Reuse the known-triangle case of test_voxelization.py.
    from test_voxelization import _grid_mesh

    grid_mesh = _grid_mesh(torch.device("cuda"))
    triton_grid = VoxelizationPipeline(block_voxel=1).run(grid_mesh)
    cutile_grid = VoxelizationPipeline(block_voxel=1, backend="cutile").run(grid_mesh)

    assert torch.equal(cutile_grid.occupancy, triton_grid.occupancy)
    assert cutile_grid.occupancy.sum().item() == 3
