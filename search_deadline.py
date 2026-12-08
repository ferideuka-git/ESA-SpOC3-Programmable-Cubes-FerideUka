"""Dual-clock hard deadlines shared by the campaign's new search modules.

Using both monotonic time and UTC epoch time keeps normal elapsed timing
monotonic while ensuring a machine suspend/wake interval consumes the wall
budget too. Child deadlines always inherit the earlier parent expiry.
"""

from __future__ import annotations

from time import monotonic, time


class SearchDeadline:
    def __init__(self, seconds: float, parent: "SearchDeadline | None" = None):
        if seconds < 0:
            raise ValueError("deadline duration cannot be negative")
        wall_now = time()
        mono_now = monotonic()
        wall_expiry = wall_now + seconds
        mono_expiry = mono_now + seconds
        if parent is not None:
            wall_expiry = min(wall_expiry, parent._wall_expiry)
            mono_expiry = min(mono_expiry, parent._mono_expiry)
        self._wall_start = wall_now
        self._mono_start = mono_now
        self._wall_expiry = wall_expiry
        self._mono_expiry = mono_expiry

    def child(self, seconds: float) -> "SearchDeadline":
        return SearchDeadline(seconds, parent=self)

    @property
    def expired(self) -> bool:
        return time() >= self._wall_expiry or monotonic() >= self._mono_expiry

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, min(self._wall_expiry - time(), self._mono_expiry - monotonic()))

    @property
    def wall_elapsed_seconds(self) -> float:
        return max(0.0, time() - self._wall_start)

    @property
    def monotonic_elapsed_seconds(self) -> float:
        return max(0.0, monotonic() - self._mono_start)
