"""cuTile translation of the exposed-face stencil kernel.

Unlike the Triton version, the face direction is a compile-time constant
(``DX``/``DY``/``DZ``): the host launches once per direction and cuTile
specializes each, instead of branching on ``program_id(1)``. Out-of-grid
neighbors read as empty through ``ct.gather``'s padding.

Not validated on a GPU yet; compare against the Triton kernel on Valar
(``test_meshing.py::test_kernel_matches_torch_fallback`` equivalent).
"""

import cuda.tile as ct


@ct.kernel
def exposed_faces_kernel(
    occupancy,  # uint8 [N, N, N]
    exposed,  # uint8 [N * N * N], one direction's flattened output
    N: ct.Constant[int],
    DX: ct.Constant[int],
    DY: ct.Constant[int],
    DZ: ct.Constant[int],
    BLOCK: ct.Constant[int],
):
    """Mark the voxel faces whose (DX, DY, DZ) neighbor is empty."""
    pid = ct.bid(0)

    n_voxels = N * N * N
    offsets = pid * BLOCK + ct.arange(BLOCK, dtype=ct.int32)
    valid = offsets < n_voxels

    x = offsets // (N * N)
    y = (offsets // N) % N
    z = offsets % N

    occupied = ct.gather(occupancy, (x, y, z), mask=valid, padding_value=0)
    neighbor = ct.gather(
        occupancy,
        (x + DX, y + DY, z + DZ),
        mask=valid,
        padding_value=0,
    )

    is_exposed = ct.astype((occupied != 0) & (neighbor == 0), ct.uint8)
    ct.scatter(exposed, offsets, is_exposed, mask=valid)
