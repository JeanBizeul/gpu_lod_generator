"""cuTile translation of the triangle-centric SAT voxelization kernel.

Differences from the Triton version (``triangle_centric.py``):

* cuTile has no masked pointer loads; scalars come from ``ct.gather`` with
  scalar indices and vectors broadcast against them.
* Instead of a data-dependent chunk loop inside the kernel, the launch grid
  is 2D: ``(triangles, cdiv(max_candidates, BLOCK))``. Chunks past a
  triangle's own candidate count fall out through the mask.
* Masking the atomic OR uses bounds checking: misses get voxel index ``N``,
  which is out of bounds, and ``ct.atomic_or`` skips out-of-bounds indices.

Not validated on a GPU yet; run ``test_voxelization.py`` with
``--backend cutile`` equivalents on Valar before trusting it.
"""

import cuda.tile as ct


@ct.function
def _separated_on_axis(v0, v1, v2, axis_x, axis_y, axis_z, eps):
    """SAT interval test of the triangle against one axis.

    ``v0``/``v1``/``v2`` are ``(x, y, z)`` component triples; components are
    tiles of candidate-voxel-relative coordinates.
    """
    p0 = v0[0] * axis_x + v0[1] * axis_y + v0[2] * axis_z
    p1 = v1[0] * axis_x + v1[1] * axis_y + v1[2] * axis_z
    p2 = v2[0] * axis_x + v2[1] * axis_y + v2[2] * axis_z

    p_min = ct.minimum(ct.minimum(p0, p1), p2)
    p_max = ct.maximum(ct.maximum(p0, p1), p2)

    # Projection radius of the unit cube centered at the origin.
    radius = 0.5 * (ct.abs(axis_x) + ct.abs(axis_y) + ct.abs(axis_z))
    tolerance = eps * (1.0 + radius)

    return (p_min > radius + tolerance) | (p_max < -radius - tolerance)


@ct.function
def _triangle_box_intersects(v0, v1, v2, eps):
    """13-axis SAT test; same axes as the Triton version."""
    e0 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
    e1 = (v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2])
    e2 = (v0[0] - v2[0], v0[1] - v2[1], v0[2] - v2[2])

    # Cube face normals.
    separated = _separated_on_axis(v0, v1, v2, 1.0, 0.0, 0.0, eps)
    separated = separated | _separated_on_axis(v0, v1, v2, 0.0, 1.0, 0.0, eps)
    separated = separated | _separated_on_axis(v0, v1, v2, 0.0, 0.0, 1.0, eps)

    # Triangle face normal.
    separated = separated | _separated_on_axis(
        v0,
        v1,
        v2,
        e0[1] * e1[2] - e0[2] * e1[1],
        e0[2] * e1[0] - e0[0] * e1[2],
        e0[0] * e1[1] - e0[1] * e1[0],
        eps,
    )

    # Each triangle edge crossed with each cube axis.
    for e in (e0, e1, e2):
        separated = separated | _separated_on_axis(v0, v1, v2, 0.0, e[2], -e[1], eps)
        separated = separated | _separated_on_axis(v0, v1, v2, -e[2], 0.0, e[0], eps)
        separated = separated | _separated_on_axis(v0, v1, v2, e[1], -e[0], 0.0, eps)

    return ~separated


@ct.kernel
def triangle_centric_kernel(
    vertices_grid,  # float32 [V, 3]
    faces,  # int32 [F, 3]
    tri_min,  # int32 [F, 3]
    tri_max,  # int32 [F, 3]
    occupancy_flags,  # int32 [N, N, N]
    N: ct.Constant[int],
    BLOCK: ct.Constant[int],
    EPS: ct.Constant[float],
):
    """Test one chunk of one triangle's candidate voxels against it."""
    triangle = ct.bid(0)
    chunk = ct.bid(1)

    lo_x = ct.gather(tri_min, (triangle, 0))
    lo_y = ct.gather(tri_min, (triangle, 1))
    lo_z = ct.gather(tri_min, (triangle, 2))
    size_x = ct.gather(tri_max, (triangle, 0)) - lo_x + 1
    size_y = ct.gather(tri_max, (triangle, 1)) - lo_y + 1
    size_z = ct.gather(tri_max, (triangle, 2)) - lo_z + 1

    vertex0 = ct.gather(faces, (triangle, 0))
    vertex1 = ct.gather(faces, (triangle, 1))
    vertex2 = ct.gather(faces, (triangle, 2))
    p0 = tuple(ct.gather(vertices_grid, (vertex0, c)) for c in range(3))
    p1 = tuple(ct.gather(vertices_grid, (vertex1, c)) for c in range(3))
    p2 = tuple(ct.gather(vertices_grid, (vertex2, c)) for c in range(3))

    # This chunk's slice of the triangle's flattened candidate box.
    offsets = chunk * BLOCK + ct.arange(BLOCK, dtype=ct.int32)
    hit = offsets < size_x * size_y * size_z

    voxel_x = lo_x + offsets % size_x
    voxel_y = lo_y + (offsets // size_x) % size_y
    voxel_z = lo_z + offsets // (size_x * size_y)

    # Candidate voxel centers; the SAT test runs in voxel-local coordinates.
    center = (
        ct.astype(voxel_x, ct.float32) + 0.5,
        ct.astype(voxel_y, ct.float32) + 0.5,
        ct.astype(voxel_z, ct.float32) + 0.5,
    )
    v0 = (p0[0] - center[0], p0[1] - center[1], p0[2] - center[2])
    v1 = (p1[0] - center[0], p1[1] - center[1], p1[2] - center[2])
    v2 = (p2[0] - center[0], p2[1] - center[1], p2[2] - center[2])

    hit = hit & _triangle_box_intersects(v0, v1, v2, EPS)

    # Misses are pushed out of bounds; atomic_or skips those indices, so
    # only real intersections touch memory.
    ix = ct.where(hit, voxel_x, N)
    ct.atomic_or(occupancy_flags, (ix, voxel_y, voxel_z), 1)
