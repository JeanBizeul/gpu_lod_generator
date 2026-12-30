"""Method 1 on real scanned models (CUDA only).

Fetch the inputs first, e.g.:

    python scripts/fetch_models.py bunny armadillo
    python -m pytest -q test_models.py

Models that were not fetched are skipped. These runs are too slow for the
Triton interpreter, so the tests require a GPU.
"""

from pathlib import Path

import pytest
import torch
import trimesh

from gpu_lod_generator.meshing import MeshingPipeline
from gpu_lod_generator.preprocessing import PreprocessingPipeline
from gpu_lod_generator.reconstruction import ReconstructionPipeline
from gpu_lod_generator.voxelization import VoxelizationPipeline

DATA_DIR = Path(__file__).resolve().parent / "data"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Model-scale runs require CUDA.",
)


@pytest.mark.parametrize(
    "name",
    ["bunny", "armadillo", "dragon", "happy", "lucy"],
)
def test_model_simplification(name: str):
    path = DATA_DIR / f"{name}.ply"
    if not path.exists():
        pytest.skip(f"{path} missing; run scripts/fetch_models.py {name}.")

    N = 64
    grid_mesh = PreprocessingPipeline(N=N, device="cuda").run(str(path))
    voxel_grid = VoxelizationPipeline().run(grid_mesh)
    face_rects = MeshingPipeline().run(voxel_grid)
    result = ReconstructionPipeline().run(face_rects)

    # Merging covers each exposed face exactly once, and actually merges.
    assert face_rects.total_area() == face_rects.n_exposed_faces
    assert face_rects.rects.shape[0] < face_rects.n_exposed_faces

    # Simplification reduces these models at N=64.
    n_faces_in = grid_mesh.load_stats["faces_final"]
    n_faces_out = result.faces.shape[0]
    assert 0 < n_faces_out < n_faces_in

    # The output bounds the union of the occupied voxels, so its signed
    # volume is the voxel count times the voxel volume. The tolerance
    # absorbs float32 accumulation over large world coordinates.
    out = trimesh.Trimesh(
        vertices=result.vertices.cpu().numpy(),
        faces=result.faces.cpu().numpy(),
        process=False,
    )
    expected = float(voxel_grid.occupancy.sum()) * voxel_grid.voxel_size**3
    assert abs(out.volume - expected) / expected < 1e-2
