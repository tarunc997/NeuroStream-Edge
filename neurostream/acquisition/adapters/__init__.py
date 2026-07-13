"""Acquisition adapters (Adapter pattern).

Adapters convert external library APIs into the NeuroStream-Edge
:class:`~neurostream.acquisition.base.SignalSource` interface, so the runtime
never depends on a specific acquisition library.

* :class:`BrainFlowAdapter` — wraps the `BrainFlow` SDK.
* :class:`LSLAdapter` — wraps the Lab Streaming Layer (`pylsl`).

Both adapters import their backing library lazily, so the package works even
when those optional dependencies are not installed.
"""

from .brainflow import BrainFlowAdapter
from .lsl import LSLAdapter

__all__ = ["BrainFlowAdapter", "LSLAdapter"]
