"""Per-triangle precomputation in voxel space."""

import triton
import triton.language as tl


@triton.jit
def triangle_bbox_kernel(
    vertices_grid,
    faces,
    tri_min,
    tri_max,
    F,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute the voxel bounding box of each triangle (inclusive indices).

    Voxel ``i`` (cube [i, i+1]) can touch a bbox [lo, hi] along an axis iff
    ``ceil(lo) - 1 <= i <= floor(hi)``. These are the tightest bounds for a
    closed cube test; a triangle strictly inside one voxel gets exactly 1
    candidate. If the SAT test uses an epsilon, widen the bounds by 1.
    Results are clamped to [0, N-1].

    Args:
        vertices_grid: Vertices in grid space, float32 [V, 3].
        faces: Triangle vertex indices, int32 [F, 3].
        tri_min: Output minimum voxel indices, int32 [F, 3].
        tri_max: Output maximum voxel indices, int32 [F, 3].
        F: Number of triangles.
        N: Grid resolution.
        BLOCK: Triangles per program (power of two).
    """
    pid = tl.program_id(0)

    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < F

    # Masked lanes read index 0, which is always a valid address.
    i0 = tl.load(faces + offsets * 3, mask, other=0)
    i1 = tl.load(faces + offsets * 3 + 1, mask, other=0)
    i2 = tl.load(faces + offsets * 3 + 2, mask, other=0)

    x0 = tl.load(vertices_grid + i0 * 3)
    y0 = tl.load(vertices_grid + i0 * 3 + 1)
    z0 = tl.load(vertices_grid + i0 * 3 + 2)

    x1 = tl.load(vertices_grid + i1 * 3)
    y1 = tl.load(vertices_grid + i1 * 3 + 1)
    z1 = tl.load(vertices_grid + i1 * 3 + 2)

    x2 = tl.load(vertices_grid + i2 * 3)
    y2 = tl.load(vertices_grid + i2 * 3 + 1)
    z2 = tl.load(vertices_grid + i2 * 3 + 2)

    min_x = tl.minimum(tl.minimum(x0, x1), x2)
    min_y = tl.minimum(tl.minimum(y0, y1), y2)
    min_z = tl.minimum(tl.minimum(z0, z1), z2)

    max_x = tl.maximum(tl.maximum(x0, x1), x2)
    max_y = tl.maximum(tl.maximum(y0, y1), y2)
    max_z = tl.maximum(tl.maximum(z0, z1), z2)

    ix0 = tl.ceil(min_x).to(tl.int32) - 1
    iy0 = tl.ceil(min_y).to(tl.int32) - 1
    iz0 = tl.ceil(min_z).to(tl.int32) - 1

    ix1 = tl.floor(max_x).to(tl.int32)
    iy1 = tl.floor(max_y).to(tl.int32)
    iz1 = tl.floor(max_z).to(tl.int32)

    # Clamp to the grid
    ix0 = tl.maximum(ix0, 0)
    iy0 = tl.maximum(iy0, 0)
    iz0 = tl.maximum(iz0, 0)

    ix1 = tl.minimum(ix1, N - 1)
    iy1 = tl.minimum(iy1, N - 1)
    iz1 = tl.minimum(iz1, N - 1)

    tl.store(tri_min + offsets * 3, ix0, mask)
    tl.store(tri_min + offsets * 3 + 1, iy0, mask)
    tl.store(tri_min + offsets * 3 + 2, iz0, mask)

    tl.store(tri_max + offsets * 3, ix1, mask)
    tl.store(tri_max + offsets * 3 + 1, iy1, mask)
    tl.store(tri_max + offsets * 3 + 2, iz1, mask)
