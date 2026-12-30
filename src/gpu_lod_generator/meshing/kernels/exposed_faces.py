"""Triton kernel for exposed-face detection (6-neighbor stencil)."""

import triton
import triton.language as tl


@triton.jit
def exposed_faces_kernel(
    occupancy_ptr,  # uint8 [N, N, N]
    exposed_ptr,  # uint8 [6, N, N, N]
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Mark voxel faces whose neighbor in that direction is empty.

    Launch grid: ``(cdiv(N^3, BLOCK), 6)``. Axis 1 is the face direction
    ``d``: ``axis = d // 2``, positive when ``d`` is even.
    """
    pid = tl.program_id(0)
    direction = tl.program_id(1)

    n_voxels = N * N * N
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_voxels

    x = offsets // (N * N)
    y = (offsets // N) % N
    z = offsets % N

    axis = direction // 2
    sign = tl.where(direction % 2 == 0, 1, -1)

    nx = x + tl.where(axis == 0, sign, 0)
    ny = y + tl.where(axis == 1, sign, 0)
    nz = z + tl.where(axis == 2, sign, 0)

    # A neighbor outside the grid counts as empty. Clamp its address so the
    # load stays legal; the loaded value is ignored for those lanes.
    inside = (0 <= nx) & (nx < N) & (0 <= ny) & (ny < N) & (0 <= nz) & (nz < N)
    neighbor_offsets = tl.where(inside, nx * N * N + ny * N + nz, 0)

    occupied = tl.load(occupancy_ptr + offsets, mask=mask, other=0)
    neighbor = tl.load(
        occupancy_ptr + neighbor_offsets,
        mask=mask & inside,
        other=0,
    )

    exposed = (occupied != 0) & (neighbor == 0)
    tl.store(
        exposed_ptr + direction * n_voxels + offsets,
        exposed.to(tl.uint8),
        mask=mask,
    )
