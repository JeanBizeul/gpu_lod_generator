# Mesh preprocessing (Triton)

Owner: **Raphaël**.

This module takes a 3D mesh file and prepares it for all the following stages.
It cleans the mesh, places it in a normalized voxel grid and precomputes useful per-triangle information.

## Where it fits

```
                    ┌→ 2. Voxelization ───→ 3. Greedy meshing ─┐
1. Preprocessing ───┤                                           ├→ 4. Reconstruction → Simplified mesh
   (this module)    └→ 5. Assignment → 6. Aggregation ─────────┘
```

## Files

The module is a Python package named `preprocessing/`:

```
preprocessing/
├── loader.py           CPU loading and cleaning (MeshLoader, MeshData)
├── kernels/            Triton kernels (GPU code only)
│   ├── bbox.py         global bounding box (2 passes)
│   ├── grid.py         grid parameters + vertex normalization
│   └── triangles.py    voxel bounding box of each triangle
├── stages.py           one host function per stage (allocates outputs, launches the kernel)
├── pipeline.py         PreprocessingPipeline: chains the stages, measures timings
├── grid_mesh.py        GridMesh: the output (mesh in grid space), interface for the next stages
└── timing.py           GpuTimer (CUDA events)

├── main.py             runs the pipeline on a mesh, checks the result, prints a report
└── data/               test meshes (icosphere.obj, dirty_cube.obj)
```

To follow the flow, read `pipeline.py` (7 steps in order), then `stages.py`, then `kernels/`.

## Usage

```python
from preprocessing import preprocess_mesh

pm = preprocess_mesh("bunny.obj", N=128)  # block and block_tri can be tuned for sweeps

# Equivalent, reusing the same pipeline (useful for benchmarks):
# from preprocessing import PreprocessingPipeline
# pm = PreprocessingPipeline(N=128, block=256, block_tri=128).run("bunny.obj")

pm.vertices_grid   # float32 [V, 3]  vertices in grid space (GPU)
pm.faces           # int32   [F, 3]  triangle indices (GPU)
pm.tri_min         # int32   [F, 3]  voxel bbox of each triangle, inclusive min
pm.tri_max         # int32   [F, 3]  voxel bbox of each triangle, inclusive max
pm.n_candidates    # int64   [F]     number of voxels in each triangle's bbox
pm.load_stats      # dict            cleaning statistics (merged vertices, removed triangles...)
pm.timings_ms      # dict            GPU time per sub-stage, in ms
pm.grid_resolution # int     N
pm.origin          # float32 [3]    (GPU)
pm.voxel_size      # float
```

## What each sub-stage does

1. **Loading and cleaning (CPU, `loader.py`)**: reads the file, merges duplicated vertices, removes degenerate triangles (zero area), duplicated triangles (regardless of winding) and then unused vertices. Cleaning statistics are returned. Vertices are output as `float32`, faces as `int32`.
2. **GPU transfer**: copies both arrays to the device.
3. **Global bounding box** (`bbox_partial_kernel`, `bbox_final_kernel`): min/max reduction in two passes. Each program processes `BLOCK = 256` vertices and writes a partial min/max, then a second kernel (one program per axis) reduces these partial results into `bmin` and `bmax`.
4. **Grid parameters** (`grid_params_kernel`): computes the voxel size and the grid origin (see formulas below).
5. **Normalization** (`normalize_vertices_kernel`): converts each vertex to grid coordinates.
6. **Per-triangle bbox** (`triangle_bbox_kernel`): for each triangle, computes the range of voxels it can touch, as integer indices.
7. **Candidates per triangle**: `n_candidates` = number of voxels in that range (product of the three side lengths).

## Coordinate convention

Voxel `(i, j, k)` is the cube `[i, i+1] × [j, j+1] × [k, k+1]` in grid space.

```
voxel_size       = max(extent_x, extent_y, extent_z) / (N - 4)
origin           = bmin - 2 * voxel_size              (two voxels of margin on the min side)
v_grid           = (v_world - origin) / voxel_size
v_world          = v_grid * voxel_size + origin
voxel of a point = floor(v_grid)
```

Voxels are **cubic**: the largest mesh dimension is used for all three axes, so shorter axes occupy fewer voxels.

**Empty border guarantee**: the mesh occupies `[2, N-2]` in grid coordinates along its largest axis. A closed triangle-cube test can mark the neighboring voxel of a point lying exactly on a face, so voxels `0` and `N-1` are never touched. This allows a flood fill from the outside and avoids out-of-grid faces in greedy meshing. Requires `N >= 5`.

## Grid and indexing

- Expected occupancy tensor: `uint8 (N, N, N)`, indexed `[x, y, z]`, **z contiguous in memory**.
- Linear index: `idx = (x * N + y) * N + z`.
- Both voxelization variants (triangle-centric and voxel-centric) must produce exactly the same grid.

## About `tri_min` and `tri_max`

- **Inclusive** voxel indices, clamped to `[0, N-1]`.
- **Tight** bounds for a closed cube test: `ceil(min) - 1` to `floor(max)`. A triangle strictly inside one voxel therefore has exactly 1 candidate. The triangle-cube test (SAT) then decides. If the SAT uses an epsilon tolerance, widen these bounds by 1.
- The number of candidate voxels of a triangle is `(tri_max - tri_min + 1)` multiplied over the three axes. It measures the load imbalance between small and large triangles (useful for the triangle-centric variant and for the report histogram).

## Timing

`timings_ms` contains, for each sub-stage: `load_clean_cpu`, `transfer_h2d`, `bbox`, `grid_params`, `normalize`, `triangle_bbox`, `n_candidates`. GPU times are measured with CUDA events (with one synchronization per sub-stage). The first call includes Triton compilation, so do a warmup call before measuring. `V` and `F` are no longer `constexpr`: switching meshes no longer recompiles the kernels (only `N` and the block sizes do).

## Dependencies

`torch` (CUDA), `triton`, `trimesh`, `numpy`. The `preprocessing/` folder must be importable as a package (it contains its `__init__.py`).

## Known limitations and improvements

- Vertices are only stored as AoS `(V, 3)`. The comparison with SoA planned in the project is not done yet.
- The final bbox reduction loads all partial results into a single program (`BLOCK_PARTIAL`). This is fine for meshes up to a few tens of millions of vertices; beyond that a third pass would be needed.
- The CPU loading time is not included in the GPU times: add it in the report if a total time is wanted.

---

**last updated: 2026-12-19**
