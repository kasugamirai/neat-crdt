"""The Semantic-Identity Graph CRDT.

A composite CRDT for directed graphs whose elements are *named by their semantic
identity* (content-addressed over creation history). It combines:

  * an OR-Set of nodes and an OR-Set of edges           (membership; merge = union)
  * a per-edge weight map  (CRDT map + deterministic aggregation)
  * a per-edge enabled flag (LWW register)
  * an event log            (grow-only CRDT; the causal graph + provenance)

State convergence (strong eventual consistency) follows because every component
is a CvRDT and merge is the component-wise join. On top of *membership*, two
application invariants are enforced by a deterministic, merge-order-independent
*view* computed at read time:

  * Referential integrity: an edge is active only if both endpoints are present.
  * Acyclicity: edges are accepted in a global order (Lamport, origin, id) and any
    that would close a cycle are skipped -- the highly-available move-operation
    technique of Kleppmann et al. (as used by Loro's movable tree), adapted to
    edges. Because the order and the greedy acceptance are deterministic
    functions of the converged state, all replicas compute the same active graph.

Skipped/!enabled/dangling edges remain in the CRDT; they are simply absent from
the active view, so no information is lost and re-merges can revive them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from .crdt.clock import LamportClock
from .crdt.lww import WeightMap
from .crdt.orset import ORSet
from .hashing import EID, h_bias, h_edge, h_input, h_node, h_output
from .naming import EventLog, Op, OpKind


class NodeKind(str, Enum):
    INPUT = "input"
    OUTPUT = "output"
    HIDDEN = "hidden"
    BIAS = "bias"


@dataclass(frozen=True)
class _Flag:
    """Tiny LWW boolean register."""

    value: bool
    lamport: int
    replica: str

    def merge(self, other: "_Flag") -> "_Flag":
        if (other.lamport, other.replica) > (self.lamport, self.replica):
            return other
        return self


@dataclass
class Phenotype:
    """The active, acyclic, referentially-consistent graph (for the NN builder)."""

    inputs: List[EID]
    outputs: List[EID]
    bias: Optional[EID]
    hidden: List[EID]
    connections: List[Tuple[EID, EID, float]]  # (src, dst, weight)

    @property
    def nodes(self) -> List[EID]:
        out = list(self.inputs)
        if self.bias is not None:
            out.append(self.bias)
        return out + self.hidden + self.outputs


class SemanticGraphCRDT:
    def __init__(self, replica_id: str):
        self.replica_id = replica_id
        self.clock = LamportClock(replica_id)
        self.nodes = ORSet(replica_id)
        self.edges = ORSet(replica_id)
        self.log = EventLog()

        self.node_meta: Dict[EID, Tuple[NodeKind, int]] = {}     # id -> (kind, index)
        self.endpoints: Dict[EID, Tuple[EID, EID]] = {}          # edge -> (src, dst)
        self.weights: Dict[EID, WeightMap] = {}                  # edge -> WeightMap
        self.enabled: Dict[EID, _Flag] = {}                      # edge -> flag
        self.edge_ts: Dict[EID, Tuple[int, str]] = {}            # edge -> (lamport, origin)
        self.cycle_skips: int = 0                                # last view: #edges dropped for acyclicity
        # Logging every weight write is costly in tight evolutionary loops and is
        # unnecessary for convergence (weights merge via WeightMap, not the log).
        # Structural creation/enable ops are always logged (the causal graph).
        self.record_data_ops: bool = False

    # ------------------------------------------------------------------ #
    # Seeding the fixed roots.
    # ------------------------------------------------------------------ #
    def seed(self, n_inputs: int, n_outputs: int, bias: bool = True) -> None:
        for i in range(n_inputs):
            nid = h_input(i)
            self.nodes.add(nid)
            self.node_meta[nid] = (NodeKind.INPUT, i)
            self.log.record(Op(OpKind.SEED_INPUT, nid, data=(i,), origin=self.replica_id))
        if bias:
            bid = h_bias()
            self.nodes.add(bid)
            self.node_meta[bid] = (NodeKind.BIAS, -1)
            self.log.record(Op(OpKind.SEED_BIAS, bid, origin=self.replica_id))
        for j in range(n_outputs):
            nid = h_output(j)
            self.nodes.add(nid)
            self.node_meta[nid] = (NodeKind.OUTPUT, j)
            self.log.record(Op(OpKind.SEED_OUTPUT, nid, data=(j,), origin=self.replica_id))

    # ------------------------------------------------------------------ #
    # Structural mutations (NEAT + generic).
    # ------------------------------------------------------------------ #
    def add_edge(self, src: EID, dst: EID, weight: float) -> EID:
        """Add (or re-affirm) a connection src -> dst. Returns its semantic id."""
        eid = h_edge(src, dst)
        self.edges.add(eid)
        self.endpoints[eid] = (src, dst)
        t = self.clock.tick()
        self._set_weight_local(eid, weight, t)
        self._merge_flag(eid, _Flag(True, t, self.replica_id))
        self._note_ts(eid, t, self.replica_id)
        self.log.record(Op(OpKind.ADD_EDGE, eid, deps=(src, dst), origin=self.replica_id))
        return eid

    def split_edge(self, eid: EID) -> Tuple[EID, EID, EID]:
        """NEAT 'add node': disable edge `eid`, insert a node, wire it in.

        Returns (new_node, edge_src_to_node, edge_node_to_dst).
        """
        src, dst = self.endpoints[eid]
        old_w = self.weights[eid].value() if eid in self.weights else 1.0
        # disable the parent edge
        t = self.clock.tick()
        self._merge_flag(eid, _Flag(False, t, self.replica_id))
        self.log.record(
            Op(OpKind.SET_ENABLED, eid, data=("en", False, self.replica_id, t),
               origin=self.replica_id)
        )
        # the new node, named from the edge it splits (recursive, coordination-free)
        node = h_node(eid)
        self.nodes.add(node)
        self.node_meta[node] = (NodeKind.HIDDEN, -1)
        self.log.record(Op(OpKind.SPLIT_EDGE, node, deps=(eid,), origin=self.replica_id))
        # classic NEAT weights: src->node = 1.0, node->dst = old weight
        e1 = self.add_edge(src, node, 1.0)
        e2 = self.add_edge(node, dst, old_w)
        return node, e1, e2

    def set_weight(self, eid: EID, value: float) -> None:
        t = self.clock.tick()
        self._set_weight_local(eid, value, t)
        if self.record_data_ops:
            self.log.record(
                Op(OpKind.SET_WEIGHT, eid,
                   data=("w", round(float(value), 9), self.replica_id, t),
                   origin=self.replica_id)
            )

    def set_enabled(self, eid: EID, value: bool) -> None:
        t = self.clock.tick()
        self._merge_flag(eid, _Flag(bool(value), t, self.replica_id))
        self.log.record(
            Op(OpKind.SET_ENABLED, eid, data=("en", bool(value), self.replica_id, t),
               origin=self.replica_id)
        )

    # generic collaborative graph editing
    def remove_edge(self, eid: EID) -> None:
        self.edges.remove(eid)
        self.log.record(Op(OpKind.REMOVE_EDGE, eid, origin=self.replica_id))

    def remove_node(self, nid: EID) -> None:
        self.nodes.remove(nid)
        self.log.record(Op(OpKind.REMOVE_NODE, nid, origin=self.replica_id))

    # ------------------------------------------------------------------ #
    # Internal helpers.
    # ------------------------------------------------------------------ #
    def _set_weight_local(self, eid: EID, value: float, lamport: int) -> None:
        wm = self.weights.get(eid)
        if wm is None:
            wm = WeightMap()
            self.weights[eid] = wm
        wm.set(self.replica_id, value, lamport)

    def _merge_flag(self, eid: EID, flag: _Flag) -> None:
        cur = self.enabled.get(eid)
        self.enabled[eid] = cur.merge(flag) if cur else flag

    def _note_ts(self, eid: EID, lamport: int, origin: str) -> None:
        cur = self.edge_ts.get(eid)
        cand = (lamport, origin)
        # min-merge => deterministic, order-independent global timestamp
        self.edge_ts[eid] = cand if cur is None or cand < cur else cur

    # ------------------------------------------------------------------ #
    # Merge (the CvRDT join).
    # ------------------------------------------------------------------ #
    def merge(self, other: "SemanticGraphCRDT") -> "SemanticGraphCRDT":
        self.nodes.merge(other.nodes)
        self.edges.merge(other.edges)
        self.log.merge(other.log)
        self.clock.witness(other.clock.t)

        # node_meta / endpoints are monotonic, content-keyed provenance caches:
        # each key maps to a single immutable value, so union is C/A/I. They are
        # never pruned on remove, but the active view filters by OR-Set membership,
        # so stale entries are inert (a place to bound memory in a production port).
        self.node_meta.update(other.node_meta)
        self.endpoints.update(other.endpoints)
        for eid, wm in other.weights.items():
            if eid in self.weights:
                self.weights[eid].merge(wm)
            else:
                self.weights[eid] = wm.copy()
        for eid, fl in other.enabled.items():
            self._merge_flag(eid, fl)
        for eid, (lt, org) in other.edge_ts.items():
            self._note_ts(eid, lt, org)
        return self

    # ------------------------------------------------------------------ #
    # The deterministic active view (referential integrity + acyclicity).
    # ------------------------------------------------------------------ #
    def _present_nodes(self) -> Set[EID]:
        return self.nodes.elements()

    def _is_enabled(self, eid: EID) -> bool:
        fl = self.enabled.get(eid)
        return fl.value if fl else True

    def active_edges(self) -> List[Tuple[EID, EID, EID, float]]:
        """Return active connections as (edge_id, src, dst, weight), acyclic."""
        present = self._present_nodes()
        # candidates: present edge, enabled, both endpoints present (ref. integrity)
        cands = []
        for eid in self.edges.elements():
            ep = self.endpoints.get(eid)
            if ep is None:
                continue
            src, dst = ep
            if src not in present or dst not in present:
                continue
            if not self._is_enabled(eid):
                continue
            cands.append(eid)
        # global, deterministic order: (lamport, origin, edge-id)
        cands.sort(key=lambda e: (self.edge_ts.get(e, (1 << 62, "")), e))

        accepted: Dict[EID, List[EID]] = {}   # src -> [dst]
        out: List[Tuple[EID, EID, EID, float]] = []
        skips = 0
        for eid in cands:
            src, dst = self.endpoints[eid]
            if src == dst or self._reaches(accepted, dst, src):
                skips += 1            # would close a cycle -> skip (highly-available move)
                continue
            accepted.setdefault(src, []).append(dst)
            w = self.weights[eid].value() if eid in self.weights else 0.0
            out.append((eid, src, dst, w))
        self.cycle_skips = skips
        return out

    @staticmethod
    def _reaches(adj: Dict[EID, List[EID]], start: EID, target: EID) -> bool:
        """Is `target` reachable from `start` in the accepted-edge graph?"""
        stack = [start]
        seen = set()
        while stack:
            cur = stack.pop()
            if cur == target:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj.get(cur, ()))
        return False

    def to_phenotype(self) -> Phenotype:
        present = self._present_nodes()
        inputs, outputs, hidden, bias = [], [], [], None
        for nid in present:
            kind, idx = self.node_meta.get(nid, (NodeKind.HIDDEN, -1))
            if kind is NodeKind.INPUT:
                inputs.append((idx, nid))
            elif kind is NodeKind.OUTPUT:
                outputs.append((idx, nid))
            elif kind is NodeKind.BIAS:
                bias = nid
            else:
                hidden.append(nid)
        inputs = [n for _, n in sorted(inputs)]
        outputs = [n for _, n in sorted(outputs)]
        hidden.sort()
        conns = [(s, d, w) for (_, s, d, w) in self.active_edges()]
        return Phenotype(inputs, outputs, bias, hidden, conns)

    # ------------------------------------------------------------------ #
    # Invariant auditing (for evaluation metrics).
    # ------------------------------------------------------------------ #
    def referential_violations(self) -> int:
        """#active edges whose endpoints are not both present (should be 0)."""
        present = self._present_nodes()
        bad = 0
        for (_eid, s, d, _w) in self.active_edges():
            if s not in present or d not in present:
                bad += 1
        return bad

    def has_cycle(self) -> bool:
        """Does the active view contain a directed cycle? (should be False)."""
        adj: Dict[EID, List[EID]] = {}
        for (_eid, s, d, _w) in self.active_edges():
            adj.setdefault(s, []).append(d)
        color: Dict[EID, int] = {}

        def dfs(u: EID) -> bool:
            color[u] = 1
            for v in adj.get(u, ()):
                c = color.get(v, 0)
                if c == 1 or (c == 0 and dfs(v)):
                    return True
            color[u] = 2
            return False

        return any(color.get(n, 0) == 0 and dfs(n) for n in list(adj.keys()))

    def copy(self) -> "SemanticGraphCRDT":
        c = SemanticGraphCRDT(self.replica_id)
        c.record_data_ops = self.record_data_ops
        c.clock = LamportClock(self.replica_id, self.clock.t)
        c.nodes = self.nodes.copy()
        c.edges = self.edges.copy()
        c.log = self.log.copy()
        c.node_meta = dict(self.node_meta)
        c.endpoints = dict(self.endpoints)
        c.weights = {e: w.copy() for e, w in self.weights.items()}
        c.enabled = dict(self.enabled)
        c.edge_ts = dict(self.edge_ts)
        return c

    def reanchor(self, new_owner: str) -> "SemanticGraphCRDT":
        """Copy with a new owning replica and weights collapsed to a single slot.

        Used for island-model *migration*: a migrant should carry its phenotype
        weights as-is rather than being averaged into the receiver's slot. The
        structural identities are untouched, so the migrant still aligns by
        semantic id with the receiver's genes.
        """
        c = self.copy()
        c.replica_id = new_owner
        c.clock = LamportClock(new_owner, self.clock.t)
        c.nodes.replica_id = new_owner
        c.edges.replica_id = new_owner
        for eid, wm in list(c.weights.items()):
            val = wm.value()
            nw = WeightMap()
            nw.set(new_owner, val, c.clock.tick())
            c.weights[eid] = nw
        return c

    # convenience
    def state_signature(self) -> Tuple:
        """Order-independent signature of the active view (for convergence checks)."""
        ph = self.to_phenotype()
        conns = sorted((s.hex(), d.hex(), round(w, 6)) for (s, d, w) in ph.connections)
        nodes = sorted(n.hex() for n in ph.nodes)
        return (tuple(nodes), tuple(conns))
