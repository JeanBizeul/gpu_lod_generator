"""Mesh preprocessing (Triton).

Loads and cleans a mesh, places it in an N^3 voxel grid and precomputes
per-triangle voxel bounding boxes for the voxelization stage.

Layout:
    loader.py             CPU loading and cleaning
    kernels/              Triton kernels (device code)
    stages.py             one host wrapper per pipeline step
    pipeline.py           pipeline orchestration and timing
    grid_mesh.py          output container (interface for later stages)
    timing.py             CUDA-event timer

Example:
    >>> from preprocessing import preprocess_mesh
    >>> pm = preprocess_mesh("bunny.obj", N=128)
"""

from .loader import MeshData, MeshLoader, load_mesh
from .grid_mesh import GridMesh
from .pipeline import PreprocessingPipeline, preprocess_mesh

__all__ = [
    "MeshData",
    "MeshLoader",
    "load_mesh",
    "GridMesh",
    "PreprocessingPipeline",
    "preprocess_mesh",
]
