"""Output container of the reconstruction stage."""

from dataclasses import dataclass, field
from pathlib import Path

import torch
import trimesh


@dataclass
class SimplifiedMesh:
    """The final simplified triangle mesh, in world space.

    ``vertices`` float32 [V, 3]; ``faces`` int32 [F, 3], wound so normals
    point away from the voxelized surface.
    """

    vertices: torch.Tensor
    faces: torch.Tensor
    timings_ms: dict[str, float] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        """Write the mesh to a file (format from the extension)."""
        trimesh.Trimesh(
            vertices=self.vertices.cpu().numpy(),
            faces=self.faces.cpu().numpy(),
            process=False,
        ).export(str(path))
