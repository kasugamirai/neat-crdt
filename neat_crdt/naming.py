"""The event causal graph and semantic-identity naming.

Every structural change is an :class:`Op` that records the identifiers it depends
on (its causal parents). The identifier of the element an op *creates* is the
content-addressed hash of those dependencies (see :mod:`neat_crdt.hashing`). The
collection of ops forms a DAG -- the *event causal graph* -- and an element's
name is precisely a Merkle hash over its ancestry in that DAG.

The :class:`EventLog` is itself a (grow-only) CRDT: merge is dictionary union
keyed by content-addressed op id. Creation ops for the *same* structural change
share an op id and collapse on merge (idempotent); weight/enable ops from
different replicas carry distinct data and are preserved.

``verify_naming`` provides a machine-checkable statement of the central claim:
for every creation op, ``element == recompute(kind, deps)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Set, Tuple

from .hashing import EID, h_bias, h_edge, h_input, h_node, h_op, h_output


class OpKind(str, Enum):
    # seeding (fixed roots)
    SEED_INPUT = "seed_input"
    SEED_OUTPUT = "seed_output"
    SEED_BIAS = "seed_bias"
    # NEAT structural mutations
    ADD_EDGE = "add_edge"
    SPLIT_EDGE = "split_edge"          # NEAT "add node": insert a node mid-edge
    # data-carrying mutations (not part of structural identity)
    SET_WEIGHT = "set_weight"
    SET_ENABLED = "set_enabled"
    # generic collaborative graph editing
    REMOVE_EDGE = "remove_edge"
    REMOVE_NODE = "remove_node"


# Ops that *create* a structural element whose identity is content-addressed.
CREATION_KINDS = {
    OpKind.SEED_INPUT,
    OpKind.SEED_OUTPUT,
    OpKind.SEED_BIAS,
    OpKind.ADD_EDGE,
    OpKind.SPLIT_EDGE,
}


@dataclass(frozen=True)
class Op:
    """An event in the causal graph.

    Parameters
    ----------
    kind:     the operation kind.
    element:  identity of the element the op concerns (created or targeted).
    deps:     causal parents (identities this op is derived from / depends on).
    data:     extra payload that is *not* part of structural identity
              (e.g. ("w", value, replica, lamport) for SET_WEIGHT).
    origin:   replica that first issued the op -- provenance only, never part of
              identity, so equivalent concurrent ops still collide.
    """

    kind: OpKind
    element: EID
    deps: Tuple[EID, ...] = ()
    data: Tuple = ()
    origin: str = ""

    @property
    def op_id(self) -> EID:
        # Creation ops: data == () -> id depends only on (kind, element, deps),
        # so equivalent concurrent creations collide and dedup on merge.
        # Mutation ops: data distinguishes contributions from different replicas.
        return h_op(self.kind.value, self.deps, salt=(self.element, self.data))

    def recompute_element(self) -> EID:
        """Recompute this op's element identity from its kind + deps."""
        if self.kind is OpKind.SEED_INPUT:
            return h_input(self.data[0])
        if self.kind is OpKind.SEED_OUTPUT:
            return h_output(self.data[0])
        if self.kind is OpKind.SEED_BIAS:
            return h_bias()
        if self.kind is OpKind.ADD_EDGE:
            src, dst = self.deps
            return h_edge(src, dst)
        if self.kind is OpKind.SPLIT_EDGE:
            (e,) = self.deps
            return h_node(e)
        return self.element  # non-creation ops: identity is the target


class EventLog:
    """Grow-only CRDT over ops; also the queryable event causal graph."""

    def __init__(self) -> None:
        self.ops: Dict[EID, Op] = {}

    def record(self, op: Op) -> Op:
        self.ops.setdefault(op.op_id, op)
        return op

    def merge(self, other: "EventLog") -> "EventLog":
        for oid, op in other.ops.items():
            self.ops.setdefault(oid, op)
        return self

    def copy(self) -> "EventLog":
        c = EventLog()
        c.ops = dict(self.ops)
        return c

    def __len__(self) -> int:
        return len(self.ops)

    def __iter__(self):
        return iter(self.ops.values())

    # ---- causal-graph queries --------------------------------------------- #
    def creation_op_for(self, element: EID) -> Op | None:
        for op in self.ops.values():
            if op.kind in CREATION_KINDS and op.element == element:
                return op
        return None

    def ancestors(self, element: EID) -> Set[EID]:
        """All elements `element` causally depends on (transitive closure)."""
        seen: Set[EID] = set()
        stack: List[EID] = [element]
        while stack:
            cur = stack.pop()
            op = self.creation_op_for(cur)
            if not op:
                continue
            for d in op.deps:
                if d not in seen:
                    seen.add(d)
                    stack.append(d)
        return seen

    def depth(self, element: EID) -> int:
        """Longest causal path from a fixed root to `element` (0 for roots)."""
        op = self.creation_op_for(element)
        if not op or not op.deps:
            return 0
        return 1 + max(self.depth(d) for d in op.deps)

    # ---- the central correctness statement -------------------------------- #
    def verify_naming(self) -> bool:
        """Every creation op's element equals the hash recomputed from its deps.

        This is the machine-checkable form of "semantic identity == Merkle hash
        over the event causal graph".
        """
        for op in self.ops.values():
            if op.kind in CREATION_KINDS and op.recompute_element() != op.element:
                return False
        return True
