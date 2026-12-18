import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np


def ring_sizes(points: int) -> np.ndarray:
    rings = max(1, min(points // 3, round(np.sqrt(np.pi * points) / 2) - 1))
    weight = np.sin(np.pi * np.arange(1, rings + 1) / (rings + 1))
    share = (points - 3 * rings) * weight / weight.sum()
    sizes = 3 + np.floor(share).astype(np.int64)
    left = points - sizes.sum()
    sizes[np.argsort(np.floor(share) - share, kind="stable")[:left]] += 1
    return sizes


def zip_rings(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    steps = np.concatenate(
        (np.arange(1, len(a) + 1) / len(a), np.arange(1, len(b) + 1) / len(b))
    )
    from_a = np.argsort(steps, kind="stable") < len(a)
    i = np.cumsum(from_a)
    j = np.cumsum(~from_a)
    return np.where(
        from_a[:, None],
        np.stack((a[(i - 1) % len(a)], b[j % len(b)], a[i % len(a)]), axis=1),
        np.stack((a[i % len(a)], b[(j - 1) % len(b)], b[j % len(b)]), axis=1),
    )


def sphere(vertices: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
    sizes = ring_sizes(vertices - 2)
    theta = np.repeat(np.pi * np.arange(1, len(sizes) + 1) / (len(sizes) + 1), sizes)
    starts = np.concatenate(([1], 1 + np.cumsum(sizes)))
    phi = (
        2
        * np.pi
        * (np.arange(vertices - 2) - np.repeat(starts[:-1] - 1, sizes))
        / np.repeat(sizes, sizes)
    )

    positions = np.empty((vertices, 3), dtype=np.float32)
    positions[0] = (0, 0, radius)
    positions[-1] = (0, 0, -radius)
    positions[1:-1, 0] = radius * np.sin(theta) * np.cos(phi)
    positions[1:-1, 1] = radius * np.sin(theta) * np.sin(phi)
    positions[1:-1, 2] = radius * np.cos(theta)

    rings = [np.arange(start, end) for start, end in pairwise(starts)]
    top, bottom = rings[0], rings[-1]
    faces = [np.stack((np.zeros_like(top), top, np.roll(top, -1)), axis=1)]
    faces += [zip_rings(a, b) for a, b in pairwise(rings)]
    faces.append(
        np.stack(
            (np.full_like(bottom, vertices - 1), np.roll(bottom, -1), bottom), axis=1
        )
    )
    return positions, np.concatenate(faces).astype(np.uint32)


def write_ply(path: Path, positions: np.ndarray, faces: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(positions)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"element face {len(faces)}\n"
        "property list uchar uint vertex_indices\n"
        "end_header\n"
    )
    records = np.empty(len(faces), dtype=[("count", "u1"), ("ids", "<u4", (3,))])
    records["count"] = 3
    records["ids"] = faces
    with path.open("wb") as out:
        out.write(header.encode("ascii"))
        out.write(positions.astype("<f4").tobytes())
        out.write(records.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a triangulated sphere as binary PLY."
    )
    parser.add_argument("vertices", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--radius", type=float, default=1.0)
    args = parser.parse_args()
    if not 5 <= args.vertices <= np.iinfo(np.uint32).max:
        parser.error("vertices must be between 5 and 2**32 - 1")
    positions, faces = sphere(args.vertices, args.radius)
    write_ply(args.output, positions, faces)
    print(f"{args.output}: {len(positions):,} vertices, {len(faces):,} triangles")


if __name__ == "__main__":
    main()
