"""Windowing layer — sliding-window generation for inference and training.

The windowing layer converts a continuous sample stream into fixed-size,
overlapping windows suitable for model inference. All generators implement
the common :class:`~neurostream.windowing.base.WindowGenerator` interface.

Generators
----------
* :class:`SlidingWindowGenerator` — overlapping windows from a buffer.
"""

from .base import WindowGenerator
from .sliding import SlidingWindowGenerator

__all__ = [
    "WindowGenerator",
    "SlidingWindowGenerator",
]
