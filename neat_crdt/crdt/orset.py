"""Observed-Remove Set (OR-Set), a state-based CvRDT.

Nodes and edges of the semantic graph are each represented by an OR-Set; merging
is set union (plus tombstone bookkeeping). The CRDT laws -- commutativity,
associativity, idempotency of merge -- give strong eventual consistency.

Design
------
Each `add(e)` stamps the element with a fresh, globally-unique *dot*
``(replica_id, seq)``. An element is *present* iff it carries at least one dot
that has not been tombstoned. `remove(e)` tombstones exactly the dots observed
locally (observed-remove semantics => concurrent add wins over a remove that
did not see it). Merge unions the add-sets and tombstone-sets, then drops
tombstoned dots.

We keep just enough delta bookkeeping (`dots_summary`) to let the network layer
measure realistic (delta) communication cost rather than full-state transfer.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Hashable, Iterator, Set, Tuple

Dot = Tuple[str, int]


class ORSet:
    def __init__(self, replica_id: str):
        self.replica_id = replica_id
        self._counter = 0
        # element -> set of supporting dots
        self.adds: Dict[Hashable, Set[Dot]] = defaultdict(set)
        # removed dots
        self.tombstones: Set[Dot] = set()

    # ---- local mutation ---------------------------------------------------- #
    def _fresh_dot(self) -> Dot:
        self._counter += 1
        return (self.replica_id, self._counter)

    def add(self, e: Hashable) -> Dot:
        d = self._fresh_dot()
        self.adds[e].add(d)
        return d

    def add_with_dot(self, e: Hashable, dot: Dot) -> None:
        """Add an element under a caller-supplied dot (used when replaying ops)."""
        self.adds[e].add(dot)
        if dot[0] == self.replica_id:
            self._counter = max(self._counter, dot[1])

    def remove(self, e: Hashable) -> Set[Dot]:
        dots = self.adds.pop(e, set())
        self.tombstones |= dots
        return dots

    # ---- queries ----------------------------------------------------------- #
    def contains(self, e: Hashable) -> bool:
        return bool(self.adds.get(e))

    __contains__ = contains

    def elements(self) -> Set[Hashable]:
        return {e for e, ds in self.adds.items() if ds}

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self.elements())

    def __len__(self) -> int:
        return len(self.elements())

    def dots_of(self, e: Hashable) -> Set[Dot]:
        return set(self.adds.get(e, set()))

    # ---- merge (the CvRDT join) -------------------------------------------- #
    def merge(self, other: "ORSet") -> "ORSet":
        for e, ds in other.adds.items():
            self.adds[e] |= ds
        self.tombstones |= other.tombstones
        for e in list(self.adds.keys()):
            self.adds[e] -= self.tombstones
            if not self.adds[e]:
                del self.adds[e]
        # never reuse a dot we have already observed for ourselves
        for (rid, seq) in self.tombstones | {d for ds in self.adds.values() for d in ds}:
            if rid == self.replica_id:
                self._counter = max(self._counter, seq)
        return self

    # ---- (de)serialization / delta sizing ---------------------------------- #
    def dots_summary(self) -> Set[Dot]:
        """All dots this replica knows about (live + tombstoned)."""
        live = {d for ds in self.adds.values() for d in ds}
        return live | self.tombstones

    def delta_to(self, other: "ORSet") -> Tuple[Dict[Hashable, Set[Dot]], Set[Dot]]:
        """Minimal add/tombstone payload `self` would send so `other` catches up."""
        known = other.dots_summary()
        add_delta: Dict[Hashable, Set[Dot]] = {}
        for e, ds in self.adds.items():
            new = ds - known
            if new:
                add_delta[e] = set(new)
        tomb_delta = self.tombstones - other.tombstones
        return add_delta, tomb_delta

    def copy(self) -> "ORSet":
        c = ORSet(self.replica_id)
        c._counter = self._counter
        c.adds = defaultdict(set, {e: set(ds) for e, ds in self.adds.items()})
        c.tombstones = set(self.tombstones)
        return c
