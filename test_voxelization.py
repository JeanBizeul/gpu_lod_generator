import os

import pytest
import torch

from gpu_lod_generator.preprocessing import GridMesh
from gpu_lod_generator.voxelization import VoxelizationPipeline


def _grid_mesh(device: torch.device = torch.device("cpu")) -> GridMesh:
    return GridMesh(
        vertices_grid=torch.tensor(
            [
                [1.1, 1.1, 1.1],
                [2.8, 1.1, 1.1],
                [1.1, 2.8, 1.1],
            ],
            dtype=torch.float32,
            device=device,
        ),
        faces=torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device),
        grid_resolution=5,
        origin=torch.zeros(3, device=device),
        voxel_size=1.0,
        tri_min=torch.tensor([[1, 1, 1]], dtype=torch.int32, device=device),
        tri_max=torch.tensor([[2, 2, 1]], dtype=torch.int32, device=device),
        n_candidates=torch.tensor([4], dtype=torch.int64, device=device),
    )


def test_pipeline_rejects_unknown_method():
    with pytest.raises(ValueError, match="method must be"):
        VoxelizationPipeline(method="unknown")


def test_triangle_centric_marks_only_sat_intersections():
    interpreter = os.environ.get("TRITON_INTERPRET") == "1"
    if not torch.cuda.is_available() and not interpreter:
        pytest.skip("Requires CUDA or TRITON_INTERPRET=1.")

    device = torch.device("cpu" if interpreter else "cuda")
    pipeline = VoxelizationPipeline(
        method="triangle-centric",
        block_voxel=1,
    )

    result = pipeline.run(_grid_mesh(device))

    assert result.occupancy.dtype == torch.bool
    assert result.occupancy.sum().item() == 3
    assert result.occupancy[1, 1, 1]
    assert result.occupancy[1, 2, 1]
    assert result.occupancy[2, 1, 1]
    assert not result.occupancy[2, 2, 1]


def test_voxel_centric_remains_unimplemented():
    pipeline = VoxelizationPipeline(method="voxel-centric")

    with pytest.raises(NotImplementedError, match="not been implemented"):
        pipeline.run(_grid_mesh())
