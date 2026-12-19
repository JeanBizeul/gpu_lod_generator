"""CPU mesh loading and cleaning (trimesh + numpy)."""

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass
class MeshData:
    """A loaded and cleaned triangle mesh.

    Attributes:
        vertices: Vertex positions, float32 [V, 3].
        faces: Triangle vertex indices, int32 [F, 3].
        stats: Cleaning statistics (counts removed at each step).
    """

    vertices: np.ndarray
    faces: np.ndarray
    stats: dict[str, int]


class MeshLoader:
    """Loads a triangle mesh and cleans it.

    Cleaning steps, in order:
        1. Merge duplicated vertices.
        2. Remove degenerate (zero-area) triangles.
        3. Remove duplicated triangles (any winding).
        4. Remove unreferenced vertices.
    """

    def load(self, path: str) -> MeshData:
        """Load and clean a mesh file.

        Args:
            path: Path to the input mesh file.

        Returns:
            Cleaned vertices, faces and statistics.

        Raises:
            ValueError: If the file is not a triangle mesh, or the mesh is
                empty before or after cleaning.
        """
        mesh = trimesh.load(path, force="mesh", process=False)

        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("Input file is not a valid triangular mesh.")

        n_vertices_raw = len(mesh.vertices)
        n_faces_raw = len(mesh.faces)

        # 1. Merge duplicated vertices (can create degenerate triangles).
        mesh.merge_vertices()

        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)

        if len(vertices) == 0 or len(faces) == 0:
            raise ValueError("Mesh is empty.")

        n_vertices_merged = len(vertices)

        # 2. Remove degenerate triangles (zero-length cross product).
        triangles = vertices[faces]

        edges_1 = triangles[:, 1] - triangles[:, 0]
        edges_2 = triangles[:, 2] - triangles[:, 0]

        cross = np.cross(edges_1, edges_2)

        valid = np.einsum("ij,ij->i", cross, cross) > 0.0

        faces = faces[valid]
        n_degenerate = int((~valid).sum())

        # 3. Remove duplicated triangles, keeping the first occurrence.
        # Sorting the indices makes the comparison independent of winding.
        n_before_dedup = len(faces)

        if n_before_dedup > 0:
            key = np.sort(faces, axis=1)
            _, first = np.unique(
                key,
                axis=0,
                return_index=True,
            )
            faces = faces[np.sort(first)]

        n_duplicates = n_before_dedup - len(faces)

        # 4. Remove unreferenced vertices and re-index the faces.
        if len(faces) == 0:
            raise ValueError("Mesh is empty after cleaning.")

        used, inverse = np.unique(
            faces,
            return_inverse=True,
        )

        vertices = vertices[used]
        faces = inverse.reshape(-1, 3)

        # Final dtypes expected by the GPU stages.
        vertices = np.ascontiguousarray(
            vertices,
            dtype=np.float32,
        )

        faces = np.ascontiguousarray(
            faces,
            dtype=np.int32,
        )

        stats = {
            "vertices_raw": n_vertices_raw,
            "faces_raw": n_faces_raw,
            "vertices_merged_away": n_vertices_raw - n_vertices_merged,
            "degenerate_faces_removed": n_degenerate,
            "duplicate_faces_removed": n_duplicates,
            "vertices_final": len(vertices),
            "faces_final": len(faces),
        }

        return MeshData(
            vertices=vertices,
            faces=faces,
            stats=stats,
        )


def load_mesh(path: str) -> MeshData:
    """Shortcut for ``MeshLoader().load(path)``.

    Args:
        path: Path to the input mesh file.

    Returns:
        Cleaned vertices, faces and statistics.
    """
    return MeshLoader().load(path)
