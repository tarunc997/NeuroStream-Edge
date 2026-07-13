"""Storage layer — storage-format-independent dataset backends.

Storage is part of the **offline** data pipeline, separated from the online
inference runtime. All backends implement the common
:class:`~neurostream.storage.base.StorageBackend` interface so the dataset
format is replaceable (Strategy pattern).

Backends
--------
* :class:`MemmapStorage` — NumPy memory-mapped file (primary).
* :class:`BinaryStorage` — raw binary file.
"""

from .base import StorageBackend
from .binary import BinaryStorage
from .memmap import MemmapStorage

__all__ = [
    "StorageBackend",
    "MemmapStorage",
    "BinaryStorage",
]
