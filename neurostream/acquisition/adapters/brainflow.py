"""BrainFlow adapter.

Wraps the `BrainFlow <https://brainflow.org/>`_ SDK so it can be used as a
:class:`~neurostream.acquisition.base.SignalSource`. BrainFlow is imported
lazily; if it is not installed a clear error is raised on first use.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..base import SignalSource


class BrainFlowAdapter(SignalSource):
    """Adapter that exposes a BrainFlow board as a :class:`SignalSource`.

    Parameters
    ----------
    board_id:
        BrainFlow board identifier (see BrainFlow docs).
    serial_port:
        Serial port string (e.g. ``"/dev/ttyUSB0"`` or ``"COM3"``).
    sample_rate:
        Sampling rate in Hz (used for metadata; the actual rate is dictated
        by the board).
    n_channels:
        Number of EEG/data channels to expose (excluding BrainFlow's aux
        and timestamp rows).
    params:
        Additional keyword arguments forwarded to
        ``brainflow.board_shim.BoardShim``.

    Notes
    -----
    Requires the optional ``brainflow`` dependency::

        pip install neurostream-edge[brainflow]
    """

    def __init__(
        self,
        board_id: int,
        serial_port: str = "",
        sample_rate: float = 250.0,
        n_channels: int = 8,
        **params: Any,
    ) -> None:
        self._board_id = board_id
        self._serial_port = serial_port
        self._sample_rate = float(sample_rate)
        self._n_channels = int(n_channels)
        self._params = params
        self._board: Any = None
        self._eeg_channels: Optional[list] = None
        self._running = False

    # ------------------------------------------------------------------
    # Lazy import
    # ------------------------------------------------------------------

    def _import_brainflow(self) -> Any:
        try:
            from brainflow.board_shim import (  # type: ignore[import-not-found]
                BoardShim,
                BrainFlowInputParams,
                BoardIds,
            )
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ImportError(
                "BrainFlow is not installed. Install it with "
                "'pip install neurostream-edge[brainflow]'."
            ) from exc
        return BoardShim, BrainFlowInputParams, BoardIds

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def sample_rate(self) -> float:
        return self._sample_rate

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def is_running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:  # pragma: no cover - requires hardware
        BoardShim, BrainFlowInputParams, _ = self._import_brainflow()
        params = BrainFlowInputParams()
        params.serial_port = self._serial_port
        for key, value in self._params.items():
            setattr(params, key, value)
        self._board = BoardShim(self._board_id, params)
        self._eeg_channels = BoardShim.get_eeg_channels(self._board_id)
        self._board.prepare_session()
        self._board.start_stream()
        self._running = True

    def stop(self) -> None:  # pragma: no cover - requires hardware
        if self._board is not None:
            self._board.stop_stream()
            self._board.release_session()
            self._board = None
        self._running = False

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def read(self, n_samples: Optional[int] = None) -> np.ndarray:  # pragma: no cover
        if self._board is None or self._eeg_channels is None:
            raise RuntimeError("Source is not started.")
        data = self._board.get_board_data() if n_samples is None else \
            self._board.get_current_board_data(int(n_samples))
        # BrainFlow returns rows = channels; transpose to (samples, channels).
        return np.asarray(data[self._eeg_channels], dtype=np.float32).T


__all__ = ["BrainFlowAdapter"]
