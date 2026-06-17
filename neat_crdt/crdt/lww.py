"""Weight layer: a CRDT map + deterministic read-time aggregation.

A 2026 result (cited in the proposal) shows that *merging weights by averaging
operations* violates the CRDT laws. We sidestep that: we never average
operations. Instead we keep a conflict-free map ``replica_id -> LWWRegister``
(each replica owns its own slot, so writes never truly conflict; LWW only
disambiguates that one writer's out-of-order updates). The *effective* weight is
a pure, deterministic function of the converged map (default: mean over slots).

Because the map is a CvRDT and the aggregation is a deterministic function of it,
the effective weight converges -- strong eventual consistency is preserved while
the numbers still get combined.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict


@dataclass(frozen=True)
class LWWRegister:
    value: float
    lamport: int
    replica_id: str

    def merge(self, other: "LWWRegister") -> "LWWRegister":
        if (other.lamport, other.replica_id) > (self.lamport, self.replica_id):
            return other
        return self


def _mean(values) -> float:
    vs = list(values)
    return sum(vs) / len(vs) if vs else 0.0


class WeightMap:
    """``replica_id -> LWWRegister`` with deterministic aggregation."""

    def __init__(self, aggregate: Callable[[list], float] = _mean):
        self.slots: Dict[str, LWWRegister] = {}
        self._aggregate = aggregate

    def set(self, replica_id: str, value: float, lamport: int) -> None:
        reg = LWWRegister(float(value), lamport, replica_id)
        cur = self.slots.get(replica_id)
        self.slots[replica_id] = cur.merge(reg) if cur else reg

    def merge(self, other: "WeightMap") -> "WeightMap":
        for rid, reg in other.slots.items():
            cur = self.slots.get(rid)
            self.slots[rid] = cur.merge(reg) if cur else reg
        return self

    def value(self) -> float:
        """Deterministic effective weight over the converged map."""
        return self._aggregate([r.value for r in self.slots.values()])

    def copy(self) -> "WeightMap":
        c = WeightMap(self._aggregate)
        c.slots = dict(self.slots)
        return c

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"WeightMap({self.value():+.3f} from {len(self.slots)} slot(s))"
