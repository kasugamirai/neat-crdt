"""A small simulated peer-to-peer network: topology, delay, partition, reconnect.

Kept deliberately simple: the experiments drive convergence with *anti-entropy*
(pairwise state/delta exchange), so the network only needs to answer "can i and j
exchange right now?", impose a delay before exchanges take effect, and account
for the volume transferred (our communication-cost metric).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class NetworkSim:
    n: int
    rng: random.Random = field(default_factory=random.Random)
    topology: str = "complete"          # "complete" or "ring"
    sync_delay: int = 1                 # ticks an exchange takes to take effect

    def __post_init__(self) -> None:
        self.t = 0
        self._partition_of: List[int] = [0] * self.n   # group id per node
        self.units_transferred: int = 0                # abstract "bytes"/genes
        self.messages: int = 0
        self._adj = self._build_adj()

    # ---- topology ---------------------------------------------------------- #
    def _build_adj(self) -> Dict[int, Set[int]]:
        adj = {i: set() for i in range(self.n)}
        if self.topology == "ring":
            for i in range(self.n):
                adj[i].add((i + 1) % self.n)
                adj[i].add((i - 1) % self.n)
        else:  # complete
            for i in range(self.n):
                adj[i] = {j for j in range(self.n) if j != i}
        return adj

    def neighbors(self, i: int) -> List[int]:
        return sorted(j for j in self._adj[i] if j != i and self.connected(i, j))

    def all_neighbors(self, i: int) -> List[int]:
        """Topological neighbors ignoring partition (for reconnect logic)."""
        return sorted(self._adj[i])

    # ---- partition / heal -------------------------------------------------- #
    def partition(self, groups: List[List[int]]) -> None:
        """Split nodes into isolated groups; only intra-group links work."""
        for gid, group in enumerate(groups):
            for node in group:
                self._partition_of[node] = gid

    def heal(self) -> None:
        self._partition_of = [0] * self.n

    def connected(self, i: int, j: int) -> bool:
        return (j in self._adj[i]) and (self._partition_of[i] == self._partition_of[j])

    def partition_groups(self) -> List[List[int]]:
        groups: Dict[int, List[int]] = {}
        for node, gid in enumerate(self._partition_of):
            groups.setdefault(gid, []).append(node)
        return list(groups.values())

    # ---- time / accounting ------------------------------------------------- #
    def tick(self) -> None:
        self.t += 1

    def record_transfer(self, units: int) -> None:
        self.units_transferred += max(0, int(units))
        self.messages += 1
