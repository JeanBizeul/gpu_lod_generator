"""Voxel occupancy grid produced by stage 2."""

from dataclasses import dataclass, field
from typing import Literal

import torch


VoxelizationMethod = Literal["triangle-centric", "voxel-centric"]


@dataclass
class VoxelGrid:
    """Surface occupancy and grid transform for later stages.

    ``occupancy[i, j, k]`` is true when that voxel intersects the input
    surface. World coordinates use ``grid * voxel_size + origin``.
    """

    occupancy: torch.Tensor
    grid_resolution: int
    origin: torch.Tensor
    voxel_size: float
    method: VoxelizationMethod
    timings_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected_shape = (self.grid_resolution,) * 3
        if self.occupancy.dtype != torch.bool:
            raise ValueError("occupancy must have dtype torch.bool.")
        if self.occupancy.shape != expected_shape:
            raise ValueError(
                f"occupancy must have shape {expected_shape}, "
                f"got {tuple(self.occupancy.shape)}."
            )
        if self.origin.shape != (3,):
            raise ValueError("origin must have shape (3,).")
        if self.occupancy.device != self.origin.device:
            raise ValueError("occupancy and origin must be on the same device.")
