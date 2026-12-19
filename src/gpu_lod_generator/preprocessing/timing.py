"""GPU timing helper."""

import torch


class GpuTimer:
    """Context manager that times a GPU section with CUDA events.

    Synchronizes on exit, so the measured work is complete when the block ends.

    Example:
        >>> timings = {}
        >>> with GpuTimer("bbox", timings):
        ...     run_kernels()
        >>> timings["bbox"]  # milliseconds
    """

    def __init__(self, name: str, timings: dict[str, float]):
        """Create a timer.

        Args:
            name: Key under which the duration is stored.
            timings: Dictionary receiving the duration, in milliseconds.
        """
        self.name = name
        self.timings = timings
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)

    def __enter__(self) -> "GpuTimer":
        """Record the start event."""
        self.start.record()

        return self

    def __exit__(self, *_: object) -> None:
        """Record the end event, synchronize and store the elapsed time.

        Returns nothing (falsy), so exceptions raised in the block are never
        suppressed.
        """
        self.end.record()
        torch.cuda.synchronize()

        self.timings[self.name] = self.start.elapsed_time(self.end)
