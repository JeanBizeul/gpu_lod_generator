# TODO

## Objective

Take a high-resolution 3D triangle mesh and produce a mesh containing significantly fewer triangles while preserving a similar shape.
We study how tile-based programming models (**Triton** and **cuTile**) and algorithmic choices influence:

- Execution time (per stage and total);
- GPU memory consumption;
- Geometric quality of the result (error compared to the original mesh);
- Scalability, followed by extension to multiple GPUs.

There is no CUDA implementation. The work is initially carried out on a single GPU, with multi-GPU support coming later.

## Team

Stages are numbered in implementation order.

| Person      | Stages                                          |
| ----------- | ----------------------------------------------- |
| **Raphaël** | 1: Mesh preprocessing                           |
| **Jean**    | 2: Voxelization and 3: Greedy meshing           |
| **Yohann**  | 4: Mesh reconstruction                          |
| (later)     | 5: Vertex assignment and 6: Vertex aggregation  |

## The six stages

| # | Stage | What it does | Alternatives to compare |
| - | ----- | ------------ | ----------------------- |
| 1 | **Mesh preprocessing** | Loads and cleans the mesh, computes the bounding box, places the mesh in a normalized voxel grid, and precomputes the voxel bounding box of each triangle. | Single implementation |
| 2 | **Voxelization** | Marks every voxel intersected by a triangle as occupied (triangle-cube SAT test). The mesh becomes a grid of cubes. | Triangle-centric vs voxel-centric |
| 3 | **Greedy meshing** | Merges adjacent coplanar voxel faces into large rectangles. A wall of 100 cubes becomes a single rectangle made of 2 triangles. | Single implementation initially |
| 4 | **Mesh reconstruction** | Builds the final mesh from the result of the selected method. | Single implementation |
| 5 | **Vertex assignment** | Assigns each vertex to the voxel containing it. | Direct indexing vs spatial sorting |
| 6 | **Vertex aggregation** | Computes one representative vertex per voxel (for example, the average of the vertices in that voxel). | Atomic accumulation vs segmented reduction |

## The two simplification methods

Both methods share stage 1 (preprocessing) and stage 4 (reconstruction). They differ in what happens between these two stages.

```text
                    ┌→ 2. Voxelization ──→ 3. Greedy meshing ─┐   Method 1 (currently in progress)
1. Preprocessing ───┤                                          ├→ 4. Reconstruction → Simplified mesh
                    └→ 5. Assignment → 6. Aggregation ────────┘   Method 2 (later)
```

### Method 1: surface voxelization + greedy meshing (stages 1, 2, 3, 4), **our current priority**

1. The mesh is converted into an occupancy grid (stage 2): every voxel intersected by a triangle is set to 1.
2. Greedy meshing (stage 3) traverses this grid, identifies exposed voxel faces, and merges those that are adjacent and lie in the same plane.
3. Reconstruction (stage 4) converts the resulting list of rectangles into a triangle mesh.

Characteristics: very significant reduction on flat surfaces, but a "staircase" appearance on curved surfaces. The level of detail is controlled by the grid resolution `N`. GPU-related interests: load balancing, binning, neighbor access (stencil).

### Method 2: vertex clustering (stages 1, 5, 6, 4), **to be done later**

1. Each vertex is assigned to the voxel containing it (stage 5).
2. All vertices within the same voxel are merged into a single representative vertex (stage 6).
3. Reconstruction (stage 4) remaps the triangles to these new vertices, then removes degenerate triangles (with two merged vertices) and duplicates.

Characteristics: better preservation of smooth shapes, with quality depending on `N`. GPU-related interests: atomic accumulation vs segmented reduction, sorting, and compaction.
