"""Global bounding box of the mesh vertices, computed as a two-pass reduction."""

import triton
import triton.language as tl


@triton.jit
def bbox_partial_kernel(
    vertices,
    partial_min,
    partial_max,
    V,
    BLOCK: tl.constexpr,
):
    """Pass 1: reduce each block of vertices to one partial min/max.

    Args:
        vertices: Input vertices, float32 [V, 3].
        partial_min: Output partial minima, float32 [num_blocks, 3].
        partial_max: Output partial maxima, float32 [num_blocks, 3].
        V: Number of vertices.
        BLOCK: Vertices per program (power of two).
    """
    pid = tl.program_id(0)

    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < V

    x = tl.load(vertices + offsets * 3, mask, other=0.0)
    y = tl.load(vertices + offsets * 3 + 1, mask, other=0.0)
    z = tl.load(vertices + offsets * 3 + 2, mask, other=0.0)

    # Masked lanes get neutral values so they never win the reduction.
    xmin = tl.min(tl.where(mask, x, float("inf")), axis=0)
    ymin = tl.min(tl.where(mask, y, float("inf")), axis=0)
    zmin = tl.min(tl.where(mask, z, float("inf")), axis=0)

    xmax = tl.max(tl.where(mask, x, float("-inf")), axis=0)
    ymax = tl.max(tl.where(mask, y, float("-inf")), axis=0)
    zmax = tl.max(tl.where(mask, z, float("-inf")), axis=0)

    tl.store(partial_min + pid * 3, xmin)
    tl.store(partial_min + pid * 3 + 1, ymin)
    tl.store(partial_min + pid * 3 + 2, zmin)

    tl.store(partial_max + pid * 3, xmax)
    tl.store(partial_max + pid * 3 + 1, ymax)
    tl.store(partial_max + pid * 3 + 2, zmax)


@triton.jit
def bbox_final_kernel(
    partial_min,
    partial_max,
    bmin,
    bmax,
    NUM_BLOCKS,
    BLOCK_PARTIAL: tl.constexpr,
):
    """Pass 2: reduce the partial boxes to the global box (one program per axis).

    Args:
        partial_min: Partial minima, float32 [NUM_BLOCKS, 3].
        partial_max: Partial maxima, float32 [NUM_BLOCKS, 3].
        bmin: Output global minimum, float32 [3].
        bmax: Output global maximum, float32 [3].
        NUM_BLOCKS: Number of partial boxes.
        BLOCK_PARTIAL: Power of two >= NUM_BLOCKS.
    """
    axis = tl.program_id(0)

    offsets = tl.arange(0, BLOCK_PARTIAL)
    mask = offsets < NUM_BLOCKS

    mins = tl.load(
        partial_min + offsets * 3 + axis,
        mask,
        other=float("inf"),
    )

    maxs = tl.load(
        partial_max + offsets * 3 + axis,
        mask,
        other=float("-inf"),
    )

    tl.store(bmin + axis, tl.min(mins, axis=0))
    tl.store(bmax + axis, tl.max(maxs, axis=0))
