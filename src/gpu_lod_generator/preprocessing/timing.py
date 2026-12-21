"""Device-aware timing helper."""

import time

import torch


class DeviceTimer:
    """Time a CPU section with a wall clock or a GPU section with CUDA events.

    CUDA timing synchronizes on exit so the measured work is complete.

    Example:
        >>> timings = {}
        >>> with DeviceTimer("bbox", timings, torch.device("cpu")):
        ...     run_kernels()
        >>> timings["bbox"]  # milliseconds
    """

    def __init__(
        self,
        name: str,
        timings: dict[str, float],
        device: torch.device,
    ):
        """Create a timer.

        Args:
            name: Key under which the duration is stored.
            timings: Dictionary receiving the duration, in milliseconds.
            device: Device where the measured work runs.
        """
        self.name = name
        self.timings = timings
        self.device = device
        self.start_event: torch.cuda.Event | None = None
        self.end_event: torch.cuda.Event | None = None
        self.start_time = 0.0
        if device.type == "cuda":
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)

    def __enter__(self) -> "DeviceTimer":
        """Record the start time or event."""
        if self.device.type == "cuda":
            if self.start_event is None:
                raise RuntimeError("CUDA timer events were not initialized.")
            self.start_event.record()
        else:
            self.start_time = time.perf_counter()

        return self

    def __exit__(self, *_: object) -> None:
        """Record and store the elapsed time.

        Returns nothing (falsy), so exceptions raised in the block are never
        suppressed.
        """
        if self.device.type == "cuda":
            if self.end_event is None or self.start_event is None:
                raise RuntimeError("CUDA timer events were not initialized.")
            self.end_event.record()
            torch.cuda.synchronize()
            elapsed_ms = self.start_event.elapsed_time(self.end_event)
        else:
            elapsed_ms = (time.perf_counter() - self.start_time) * 1e3
        self.timings[self.name] = elapsed_ms
