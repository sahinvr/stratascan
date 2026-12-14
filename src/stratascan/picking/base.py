"""Shared result schema for first-break picking algorithms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PickResult:
    """First-break pick output for a single gather from a picking algorithm.

    Attributes:
        method: Name of the picker (e.g. `"sta_lta"`, `"aic"`).
        pick_times_s: Picked arrival times in seconds (`np.nan` for unpicked/invalid traces).
        pick_samples: Picked 0-based sample indices (`-1` for unpicked/invalid traces).
        scores: Per-trace normalized pick quality / confidence score in `[0.0, 1.0]`.
        valid_mask: Boolean mask indicating which traces produced valid picks.
    """

    method: str
    pick_times_s: NDArray[np.float64]
    pick_samples: NDArray[np.int64]
    scores: NDArray[np.float64]
    valid_mask: NDArray[np.bool_]

    @property
    def n_traces(self) -> int:
        """Total number of traces evaluated."""
        return int(self.pick_times_s.size)

    @property
    def n_picked(self) -> int:
        """Number of traces with finite valid picks."""
        return int(np.sum(self.valid_mask & np.isfinite(self.pick_times_s)))
