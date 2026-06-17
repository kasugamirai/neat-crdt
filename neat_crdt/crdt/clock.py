"""Lamport clock for ordering (used by LWW weight slots and the move-op log)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LamportClock:
    replica_id: str
    t: int = 0

    def tick(self) -> int:
        self.t += 1
        return self.t

    def witness(self, other_t: int) -> int:
        """Advance to at least `other_t` (on receiving a remote timestamp)."""
        self.t = max(self.t, other_t)
        return self.t
