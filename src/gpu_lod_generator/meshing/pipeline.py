"""Stage 3 orchestration: occupancy grid to merged face rectangles."""

from ..preprocessing.timing import DeviceTimer
from ..voxelization import VoxelGrid
from .face_rects import FaceRects
from .stages import compute_exposed_faces, compute_exposed_faces_cutile, merge_faces


class MeshingPipeline:
    """Turn a voxel occupancy grid into merged face rectangles.

    Exposed-face stencil (Triton or cuTile on CUDA, PyTorch on CPU), then
    rectangle merging per face plane (PyTorch). ``block`` is the voxels per
    program (power of two); ``backend`` is ``"triton"`` or ``"cutile"``.
    """

    def __init__(self, block: int = 256, backend: str = "triton"):
        if block <= 0 or block & (block - 1):
            raise ValueError("block must be a positive power of two.")
        if backend not in {"triton", "cutile"}:
            raise ValueError("backend must be 'triton' or 'cutile'.")
        self.block = block
        self.backend = backend

    def run(self, voxel_grid: VoxelGrid) -> FaceRects:
        """Mesh a stage 2 occupancy grid."""
        timings_ms: dict[str, float] = {}
        device = voxel_grid.occupancy.device

        with DeviceTimer("exposed_faces", timings_ms, device):
            stencil = (
                compute_exposed_faces
                if self.backend == "triton"
                else compute_exposed_faces_cutile
            )
            exposed = stencil(voxel_grid.occupancy, self.block)

        with DeviceTimer("merge_faces", timings_ms, device):
            rects = merge_faces(exposed)
            n_exposed = int(exposed.sum())

        return FaceRects(
            rects=rects,
            n_exposed_faces=n_exposed,
            grid_resolution=voxel_grid.grid_resolution,
            origin=voxel_grid.origin,
            voxel_size=voxel_grid.voxel_size,
            timings_ms=timings_ms,
        )
