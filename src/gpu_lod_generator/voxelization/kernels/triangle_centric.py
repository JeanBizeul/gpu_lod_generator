"""Triton kernel for triangle-centric surface voxelization."""

import triton
import triton.language as tl


@triton.jit
def _separated_on_axis(
    v0x,
    v0y,
    v0z,
    v1x,
    v1y,
    v1z,
    v2x,
    v2y,
    v2z,
    axis_x,
    axis_y,
    axis_z,
    EPS: tl.constexpr,
):
    # Project all three triangle vertices onto this axis. The axes do not
    # need to be normalized: scaling the projections also scales the radius.
    p0 = v0x * axis_x + v0y * axis_y + v0z * axis_z
    p1 = v1x * axis_x + v1y * axis_y + v1z * axis_z
    p2 = v2x * axis_x + v2y * axis_y + v2z * axis_z

    p_min = tl.minimum(tl.minimum(p0, p1), p2)
    p_max = tl.maximum(tl.maximum(p0, p1), p2)

    # The voxel is a unit cube centered at (0, 0, 0). Its projection radius
    # onto an arbitrary axis is half the sum of the absolute axis components.
    radius = 0.5 * (tl.abs(axis_x) + tl.abs(axis_y) + tl.abs(axis_z))

    # Treat values very close to the boundary as touching, not separated.
    tolerance = EPS * (1.0 + radius)

    return (p_min > radius + tolerance) | (p_max < -radius - tolerance)


@triton.jit
def _triangle_box_intersects(
    v0x,
    v0y,
    v0z,
    v1x,
    v1y,
    v1z,
    v2x,
    v2y,
    v2z,
    EPS: tl.constexpr,
):
    # The vertices are relative to the voxel center, so each voxel is now
    # the same unit cube centered at the origin.

    # Triangle edges: v0 -> v1, v1 -> v2, and v2 -> v0.
    e0x = v1x - v0x
    e0y = v1y - v0y
    e0z = v1z - v0z

    e1x = v2x - v1x
    e1y = v2y - v1y
    e1z = v2z - v1z

    e2x = v0x - v2x
    e2y = v0y - v2y
    e2z = v0z - v2z

    # Separating Axis Theorem (SAT): first test the cube's three face normals
    # (the x, y, and z axes). If any projection intervals do not overlap, the
    # triangle and voxel cannot intersect.
    separated = (
        _separated_on_axis(
            v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
            1.0, 0.0, 0.0, EPS,
        )
        | _separated_on_axis(
            v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
            0.0, 1.0, 0.0, EPS,
        )
        | _separated_on_axis(
            v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
            0.0, 0.0, 1.0, EPS,
        )
    )

    # The triangle's own face normal is the cross product of two edges.
    # It is the fourth SAT axis.
    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        e0y * e1z - e0z * e1y,
        e0z * e1x - e0x * e1z,
        e0x * e1y - e0y * e1x,
        EPS,
    )

    # The remaining nine SAT axes are each triangle edge crossed with each
    # cube axis. For example, edge x X = (0, edge.z, -edge.y).
    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        0.0, e0z, -e0y, EPS,
    )
    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        -e0z, 0.0, e0x, EPS,
    )
    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        e0y, -e0x, 0.0, EPS,
    )

    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        0.0, e1z, -e1y, EPS,
    )
    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        -e1z, 0.0, e1x, EPS,
    )
    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        e1y, -e1x, 0.0, EPS,
    )

    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        0.0, e2z, -e2y, EPS,
    )
    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        -e2z, 0.0, e2x, EPS,
    )
    separated = separated | _separated_on_axis(
        v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z,
        e2y, -e2x, 0.0, EPS,
    )

    # An intersection exists only when none of the 13 axes separates them.
    return ~separated


@triton.jit
def triangle_centric_kernel(
    vertices_grid_ptr,
    faces_ptr,
    tri_min_ptr,
    tri_max_ptr,
    occupancy_flags_ptr,
    N: tl.constexpr,
    BLOCK_CANDIDATES: tl.constexpr,
    EPS: tl.constexpr,
):
    """Test each triangle against the voxels in its inclusive voxel bounds."""
    # The launch grid has one Triton program per triangle, so this program ID
    # is also the triangle's row in faces, tri_min, and tri_max.
    triangle_id = tl.program_id(0)

    # Bounds are inclusive voxel indices produced by preprocessing.
    lo_x = tl.load(tri_min_ptr + triangle_id * 3)
    lo_y = tl.load(tri_min_ptr + triangle_id * 3 + 1)
    lo_z = tl.load(tri_min_ptr + triangle_id * 3 + 2)
    hi_x = tl.load(tri_max_ptr + triangle_id * 3)
    hi_y = tl.load(tri_max_ptr + triangle_id * 3 + 1)
    hi_z = tl.load(tri_max_ptr + triangle_id * 3 + 2)

    # Both arrays are flattened [rows, 3] tensors: each row contains x, y, z
    # (or three vertex indices for faces).
    face_offset = triangle_id * 3
    vertex0 = tl.load(faces_ptr + face_offset)
    vertex1 = tl.load(faces_ptr + face_offset + 1)
    vertex2 = tl.load(faces_ptr + face_offset + 2)

    # vertices_grid is also flattened [vertex, 3]; fetch the xyz coordinates
    # for the three vertices referenced by this face.
    p0x = tl.load(vertices_grid_ptr + vertex0 * 3)
    p0y = tl.load(vertices_grid_ptr + vertex0 * 3 + 1)
    p0z = tl.load(vertices_grid_ptr + vertex0 * 3 + 2)
    p1x = tl.load(vertices_grid_ptr + vertex1 * 3)
    p1y = tl.load(vertices_grid_ptr + vertex1 * 3 + 1)
    p1z = tl.load(vertices_grid_ptr + vertex1 * 3 + 2)
    p2x = tl.load(vertices_grid_ptr + vertex2 * 3)
    p2y = tl.load(vertices_grid_ptr + vertex2 * 3 + 1)
    p2z = tl.load(vertices_grid_ptr + vertex2 * 3 + 2)

    # Number of candidate voxels in this triangle's bounding box.
    size_x = hi_x - lo_x + 1
    size_y = hi_y - lo_y + 1
    size_z = hi_z - lo_z + 1
    if size_x <= 0 or size_y <= 0 or size_z <= 0:
        return
    candidate_count = size_x * size_y * size_z

    # A triangle may cover more voxels than fit in one Triton block. Walk its
    # candidates in chunks; the last chunk can contain masked-off lanes.
    for chunk_start in range(0, candidate_count, BLOCK_CANDIDATES):
        offsets = chunk_start + tl.arange(0, BLOCK_CANDIDATES)
        mask = offsets < candidate_count

        # Decode each flat candidate offset into a voxel coordinate inside
        # [lo, hi]. The mask keeps excess lanes in the final chunk inactive.
        voxel_x = lo_x + offsets % size_x
        voxel_y = lo_y + (offsets // size_x) % size_y
        voxel_z = lo_z + offsets // (size_x * size_y)

        # Move the triangle into each candidate voxel's local coordinate
        # system by subtracting that voxel's center.
        center_x = voxel_x.to(tl.float32) + 0.5
        center_y = voxel_y.to(tl.float32) + 0.5
        center_z = voxel_z.to(tl.float32) + 0.5

        v0x = p0x - center_x
        v0y = p0y - center_y
        v0z = p0z - center_z
        v1x = p1x - center_x
        v1y = p1y - center_y
        v1z = p1z - center_z
        v2x = p2x - center_x
        v2y = p2y - center_y
        v2z = p2z - center_z

        intersects = _triangle_box_intersects(
            v0x, v0y, v0z,
            v1x, v1y, v1z,
            v2x, v2y, v2z,
            EPS,
        )
        hit = mask & intersects

        # Convert [x, y, z] to the linear offset of a contiguous [N, N, N]
        # tensor. Several triangles may hit the same voxel, so use an atomic
        # OR rather than a plain store to avoid write races.
        linear_index = voxel_x * N * N + voxel_y * N + voxel_z

        tl.atomic_or(
            occupancy_flags_ptr + linear_index,
            1,
            mask=hit,
            sem="relaxed",
        )
