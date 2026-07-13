"""Acquisition layer — continuous biosignal source abstraction.

The acquisition layer is responsible for obtaining a continuous stream of
multi-channel samples from a sensor (or simulator). All sources implement the
common :class:`~neurostream.acquisition.base.SignalSource` interface so the
runtime is signal-agnostic and hardware-independent.

Sources
-------
* :class:`SimulatedSignalSource` — synthetic signal generator (no hardware).

Adapters
--------
* :class:`~neurostream.acquisition.adapters.BrainFlowAdapter`
* :class:`~neurostream.acquisition.adapters.LSLAdapter`
"""

from .base import SignalSource
from .simulator import SimulatedSignalSource

__all__ = [
    "SignalSource",
    "SimulatedSignalSource",
]
