"""Naive local-ID graph: the baseline the proposal compares against.

A replica with no coordination-free naming assigns *locally sequential* ids to
structural elements it creates. Edges between pre-existing nodes can still be
keyed by endpoints, but a node created by splitting an edge has no pre-existing
identity, so each replica invents its own id. When two replicas independently
perform the *same* split, they mint *different* node ids; merging then duplicates
the innovation, and the duplication cascades to every edge touching that node.

This is exactly the misalignment that semantic-identity naming removes. We use it
only to *quantify* the gap (alignment correctness, structural duplication).
"""

from __future__ import annotations

from typing import Dict, Set, Tuple

NodeId = Tuple
EdgeId = Tuple


class NaiveLocalIDGraph:
    def __init__(self, replica_id: str):
        self.replica_id = replica_id
        self._counter = 0
        self.nodes: Set[NodeId] = set()
        self.hidden: Set[NodeId] = set()
        self.edges: Dict[EdgeId, float] = {}
        self.enabled: Dict[EdgeId, bool] = {}

    def seed(self, n_inputs: int, n_outputs: int, bias: bool = True) -> None:
        for i in range(n_inputs):
            self.nodes.add(("in", i))
        if bias:
            self.nodes.add(("bias",))
        for j in range(n_outputs):
            self.nodes.add(("out", j))

    def add_edge(self, u: NodeId, v: NodeId, w: float = 0.0) -> EdgeId:
        eid = (u, v)  # endpoint-keyed: aligns *only* when endpoints already agree
        self.edges[eid] = w
        self.enabled[eid] = True
        return eid

    def split_edge(self, eid: EdgeId, w: float = 1.0) -> NodeId:
        u, v = eid
        self.enabled[eid] = False
        nid = (self.replica_id, "h", self._counter)  # <-- local, replica-specific
        self._counter += 1
        self.nodes.add(nid)
        self.hidden.add(nid)
        self.add_edge(u, nid, 1.0)
        self.add_edge(nid, v, w)
        return nid

    def merge(self, other: "NaiveLocalIDGraph") -> "NaiveLocalIDGraph":
        self.nodes |= other.nodes
        self.hidden |= other.hidden
        for eid, w in other.edges.items():
            self.edges.setdefault(eid, w)
        for eid, en in other.enabled.items():
            # disabled-wins keeps parity with the split semantics
            self.enabled[eid] = self.enabled.get(eid, True) and en
        return self

    def active_edges_sorted(self):
        return sorted((e for e, on in self.enabled.items() if on),
                      key=lambda e: (str(e[0]), str(e[1])))

    # ---- metrics ---------------------------------------------------------- #
    @property
    def n_hidden(self) -> int:
        return len(self.hidden)

    @property
    def n_active_edges(self) -> int:
        return sum(1 for e, on in self.enabled.items() if on)
