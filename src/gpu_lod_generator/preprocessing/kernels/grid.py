"""Grid definition and vertex normalization (world space -> grid space)."""

import triton
import triton.language as tl


@triton.jit
def grid_params_kernel(
    bmin,
    bmax,
    origin,
    voxel_size,
    N: tl.constexpr,
):
    """Compute the grid origin and the (cubic) voxel size.

    The largest mesh extent is mapped to [2, N-2] in grid space::

        voxel_size = max_extent / (N - 4)
        origin     = bmin - 2 * voxel_size

    A closed triangle-cube test also marks the neighbour of a point lying on a
    voxel face, so a 2-voxel margin guarantees voxels 0 and N-1 stay empty.

    Args:
        bmin: Global minimum, float32 [3].
        bmax: Global maximum, float32 [3].
        origin: Output grid origin (world space), float32 [3].
        voxel_size: Output voxel size, float32 scalar.
        N: Grid resolution (>= 5).
    """
    axis = tl.arange(0, 4)  # padded to 4: tl.arange needs a power of two
    mask = axis < 3

    mins = tl.load(bmin + axis, mask, other=0.0)
    maxs = tl.load(bmax + axis, mask, other=0.0)

    extent = maxs - mins

    max_extent = tl.max(
        tl.where(mask, extent, float("-inf")),
        axis=0,
    )

    size = max_extent / (N - 4)

    origins = mins - 2.0 * size

    tl.store(origin + axis, origins, mask)
    tl.store(voxel_size, size)


@triton.jit
def normalize_vertices_kernel(
    vertices,
    vertices_grid,
    origin,
    voxel_size,
    V,
    BLOCK: tl.constexpr,
):
    """Convert vertices to grid space: ``v_grid = (v_world - origin) / voxel_size``.

    Args:
        vertices: Input vertices (world space), float32 [V, 3].
        vertices_grid: Output vertices (grid space), float32 [V, 3].
        origin: Grid origin, float32 [3].
        voxel_size: Voxel size, float32 scalar.
        V: Number of vertices.
        BLOCK: Vertices per program (power of two).
    """
    pid = tl.program_id(0)

    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < V

    size = tl.load(voxel_size)

    ox = tl.load(origin + 0)
    oy = tl.load(origin + 1)
    oz = tl.load(origin + 2)

    x = tl.load(vertices + offsets * 3, mask, other=0.0)
    y = tl.load(vertices + offsets * 3 + 1, mask, other=0.0)
    z = tl.load(vertices + offsets * 3 + 2, mask, other=0.0)

    gx = (x - ox) / size
    gy = (y - oy) / size
    gz = (z - oz) / size

    tl.store(vertices_grid + offsets * 3, gx, mask)
    tl.store(vertices_grid + offsets * 3 + 1, gy, mask)
    tl.store(vertices_grid + offsets * 3 + 2, gz, mask)
