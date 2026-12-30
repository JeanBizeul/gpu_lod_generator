"""Host-side steps of greedy meshing: exposed faces, then rectangle merging."""

import os

import torch
import triton

from .face_rects import direction_axes
from .kernels import exposed_faces_kernel


def compute_exposed_faces(occupancy: torch.Tensor, block: int) -> torch.Tensor:
    """Find the voxel faces that border an empty voxel.

    Takes a bool [N, N, N] occupancy grid; returns bool [6, N, N, N],
    indexed by direction.
    """
    if occupancy.dtype != torch.bool:
        raise ValueError("occupancy must have dtype torch.bool.")
    if block <= 0 or block & (block - 1):
        raise ValueError("block must be a positive power of two.")

    if occupancy.device.type == "cpu" and os.environ.get("TRITON_INTERPRET") != "1":
        return _exposed_faces_torch(occupancy)

    N = occupancy.shape[0]
    occupancy_u8 = occupancy.to(torch.uint8).contiguous()
    exposed = torch.empty((6, N, N, N), dtype=torch.uint8, device=occupancy.device)

    exposed_faces_kernel[(triton.cdiv(N * N * N, block), 6)](
        occupancy_u8,
        exposed,
        N=N,
        BLOCK=block,
    )

    return exposed != 0


def compute_exposed_faces_cutile(
    occupancy: torch.Tensor,
    block: int,
) -> torch.Tensor:
    """cuTile version of :func:`compute_exposed_faces`.

    The direction is a compile-time constant of the cuTile kernel, so this
    launches once per direction instead of using a 2D grid.
    """
    import cuda.tile as ct

    from .kernels.exposed_faces_cutile import (
        exposed_faces_kernel as cutile_kernel,
    )

    if occupancy.dtype != torch.bool:
        raise ValueError("occupancy must have dtype torch.bool.")
    if block <= 0 or block & (block - 1):
        raise ValueError("block must be a positive power of two.")
    if occupancy.device.type != "cuda":
        raise RuntimeError("The cuTile backend requires a CUDA device.")

    N = occupancy.shape[0]
    occupancy_u8 = occupancy.to(torch.uint8).contiguous()
    exposed = torch.empty(
        (6, N * N * N),
        dtype=torch.uint8,
        device=occupancy.device,
    )

    for direction in range(6):
        axis, sign, _, _ = direction_axes(direction)
        offset = [0, 0, 0]
        offset[axis] = sign
        ct.launch(
            torch.cuda.current_stream(),
            (ct.cdiv(N * N * N, block), 1, 1),
            cutile_kernel,
            (occupancy_u8, exposed[direction], N, *offset, block),
        )

    return (exposed != 0).reshape(6, N, N, N)


def _exposed_faces_torch(occupancy: torch.Tensor) -> torch.Tensor:
    """PyTorch fallback of :func:`compute_exposed_faces` (same convention)."""
    exposed = torch.zeros(
        (6, *occupancy.shape), dtype=torch.bool, device=occupancy.device
    )
    for direction in range(6):
        axis, sign, _, _ = direction_axes(direction)
        # Shift the grid by -sign along `axis` to bring each voxel's neighbor
        # into its own cell; cells shifted in from outside stay empty.
        neighbor = torch.zeros_like(occupancy)
        src = [slice(None)] * 3
        dst = [slice(None)] * 3
        if sign > 0:
            src[axis], dst[axis] = slice(1, None), slice(None, -1)
        else:
            src[axis], dst[axis] = slice(None, -1), slice(1, None)
        neighbor[tuple(dst)] = occupancy[tuple(src)]
        exposed[direction] = occupancy & ~neighbor
    return exposed


def merge_faces(exposed: torch.Tensor) -> torch.Tensor:
    """Merge exposed faces into axis-aligned rectangles, per plane.

    Each face plane (one direction, one plane coordinate) is treated as a 2D
    mask. Faces merge into maximal runs along ``u``, and runs with identical
    ``u`` extent stack along ``v``. This covers every exposed face exactly
    once; the cover is not always the minimal rectangle count, but unlike
    classic greedy meshing every step is a data-parallel tensor operation.

    Returns int32 [R, 6] rows ``(direction, plane, u0, v0, u1, v1)``
    (see :mod:`.face_rects`).
    """
    parts = []
    for direction in range(6):
        axis, sign, u_axis, v_axis = direction_axes(direction)
        # Reorder to [w, v, u]: w picks the plane, runs go along u.
        mask = exposed[direction].permute(axis, v_axis, u_axis)
        rects = _merge_planes(mask)
        if len(rects) == 0:
            continue
        w, v0, u0, u1, v1 = rects
        # A positive face of voxel w lies on plane w+1, a negative one on w.
        plane = w + (1 if sign > 0 else 0)
        column = torch.full_like(w, direction)
        parts.append(torch.stack([column, plane, u0, v0, u1, v1], dim=1))

    if not parts:
        return torch.zeros((0, 6), dtype=torch.int32, device=exposed.device)
    return torch.cat(parts).to(torch.int32)


def _merge_planes(mask: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Merge one direction's bool [W, V, U] mask into ``(w, v0, u0, u1, v1)``."""
    W, V, U = mask.shape

    # Maximal runs along u: a run starts where the mask turns on and ends
    # where it turns off, found by differentiating the zero-padded rows.
    padded = torch.zeros((W, V, U + 1), dtype=torch.int8, device=mask.device)
    padded[:, :, :U] = mask.to(torch.int8)
    padded[:, :, 1:] -= mask.to(torch.int8)

    starts = (padded == 1).nonzero()  # (w, v, u0), lexicographic
    ends = (padded == -1).nonzero()  # (w, v, u1 + 1), same order
    if len(starts) == 0:
        return ()

    w, v, u0 = starts.unbind(dim=1)
    u1 = ends[:, 2] - 1

    # Stack runs along v: runs merge when they share (w, u0, u1) and sit on
    # consecutive v. Sorting by (w, u0, u1, v) makes mergeable runs adjacent.
    K = max(W, V, U) + 1
    order = (((w * K + u0) * K + u1) * K + v).argsort()
    w, v, u0, u1 = w[order], v[order], u0[order], u1[order]

    merges = (
        (w[1:] == w[:-1])
        & (u0[1:] == u0[:-1])
        & (u1[1:] == u1[:-1])
        & (v[1:] == v[:-1] + 1)
    )
    is_first = torch.ones(len(w), dtype=torch.bool, device=mask.device)
    is_first[1:] = ~merges

    first = is_first.nonzero().squeeze(1)
    last = torch.cat([first[1:] - 1, first.new_tensor([len(w) - 1])])
    return w[first], v[first], u0[first], u1[first], v[last]
