"""Stages 3 and 4, and method 1 end to end."""

import os

import pytest
import torch
import trimesh

from gpu_lod_generator.meshing import MeshingPipeline
from gpu_lod_generator.meshing.stages import (
    _exposed_faces_torch,
    compute_exposed_faces,
)
from gpu_lod_generator.preprocessing import PreprocessingPipeline
from gpu_lod_generator.reconstruction import ReconstructionPipeline
from gpu_lod_generator.voxelization import VoxelGrid, VoxelizationPipeline


def _voxel_grid(occupancy: torch.Tensor, voxel_size: float = 1.0) -> VoxelGrid:
    return VoxelGrid(
        occupancy=occupancy,
        grid_resolution=occupancy.shape[0],
        origin=torch.zeros(3, device=occupancy.device),
        voxel_size=voxel_size,
        method="triangle-centric",
    )


def _reconstruct(occupancy: torch.Tensor, voxel_size: float = 1.0) -> trimesh.Trimesh:
    rects = MeshingPipeline().run(_voxel_grid(occupancy, voxel_size))
    mesh = ReconstructionPipeline().run(rects)
    return trimesh.Trimesh(
        vertices=mesh.vertices.cpu().numpy(),
        faces=mesh.faces.cpu().numpy(),
        process=False,
    )


def _slab(n: int = 6) -> torch.Tensor:
    """A 3x2x1 slab: x in [1, 3], y in [1, 2], z = 1."""
    occupancy = torch.zeros((n, n, n), dtype=torch.bool)
    occupancy[1:4, 1:3, 1] = True
    return occupancy


def test_single_voxel_becomes_a_unit_cube():
    occupancy = torch.zeros((5, 5, 5), dtype=torch.bool)
    occupancy[2, 2, 2] = True

    rects = MeshingPipeline().run(_voxel_grid(occupancy))
    assert rects.n_exposed_faces == 6
    assert rects.rects.shape == (6, 6)
    assert (rects.rects[:, 2:6] == 2).all()  # every rect is 1x1 at (2, 2)
    # Positive planes sit one past the voxel, negative planes on it.
    planes = {(int(d), int(p)) for d, p in rects.rects[:, :2].tolist()}
    assert planes == {(0, 3), (1, 2), (2, 3), (3, 2), (4, 3), (5, 2)}

    cube = _reconstruct(occupancy, voxel_size=0.5)
    assert len(cube.vertices) == 8
    assert len(cube.faces) == 12
    assert cube.is_watertight
    # Positive volume means every face is wound outward.
    assert cube.volume == 0.5**3


def test_slab_merges_into_one_rect_per_side():
    rects = MeshingPipeline().run(_voxel_grid(_slab()))
    assert rects.n_exposed_faces == 2 * (3 * 2 + 3 * 1 + 2 * 1)
    assert rects.rects.shape[0] == 6
    assert rects.total_area() == rects.n_exposed_faces

    slab = _reconstruct(_slab())
    assert slab.is_watertight
    assert slab.volume == 3 * 2 * 1
    assert len(slab.faces) == 12  # two triangles per merged side


def test_random_grid_invariants():
    torch.manual_seed(0)
    occupancy = torch.zeros((12, 12, 12), dtype=torch.bool)
    occupancy[1:-1, 1:-1, 1:-1] = torch.rand((10, 10, 10)) < 0.3

    rects = MeshingPipeline().run(_voxel_grid(occupancy))
    # Merging covers each exposed face exactly once.
    assert rects.total_area() == rects.n_exposed_faces

    # The reconstructed surface bounds the union of the occupied voxels, so
    # its signed volume equals the voxel count exactly (modulo float32).
    mesh = _reconstruct(occupancy)
    expected = float(occupancy.sum())
    assert abs(mesh.volume - expected) / expected < 1e-5


def test_stencil_kernel_matches_torch_fallback():
    interpreter = os.environ.get("TRITON_INTERPRET") == "1"
    if not torch.cuda.is_available() and not interpreter:
        pytest.skip("Requires CUDA or TRITON_INTERPRET=1.")

    device = torch.device("cpu" if interpreter else "cuda")
    torch.manual_seed(1)
    occupancy = (torch.rand((8, 8, 8)) < 0.4).to(device)

    from_kernel = compute_exposed_faces(occupancy, block=64)
    expected = _exposed_faces_torch(occupancy)

    assert torch.equal(from_kernel.cpu(), expected.cpu())


def test_icosphere_end_to_end(tmp_path):
    interpreter = os.environ.get("TRITON_INTERPRET") == "1"
    if not torch.cuda.is_available() and not interpreter:
        pytest.skip("Requires CUDA or TRITON_INTERPRET=1.")
    device = "cpu" if interpreter else "cuda"

    source = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    mesh_path = tmp_path / "icosphere.ply"
    source.export(str(mesh_path))

    grid_mesh = PreprocessingPipeline(N=16, device=device).run(str(mesh_path))
    voxel_grid = VoxelizationPipeline(block_voxel=64).run(grid_mesh)
    face_rects = MeshingPipeline(block=64).run(voxel_grid)
    result = ReconstructionPipeline().run(face_rects)

    assert face_rects.total_area() == face_rects.n_exposed_faces
    assert face_rects.rects.shape[0] < face_rects.n_exposed_faces

    # Signed volume == occupied voxels x voxel volume (winding check), and
    # the output stays within 2 voxels of the input's bounding box.
    out = trimesh.Trimesh(
        vertices=result.vertices.cpu().numpy(),
        faces=result.faces.cpu().numpy(),
        process=False,
    )
    expected = float(voxel_grid.occupancy.sum()) * voxel_grid.voxel_size**3
    assert abs(out.volume - expected) / expected < 1e-4
    margin = 2.05 * voxel_grid.voxel_size
    assert (out.bounds[0] >= source.bounds[0] - margin).all()
    assert (out.bounds[1] <= source.bounds[1] + margin).all()
