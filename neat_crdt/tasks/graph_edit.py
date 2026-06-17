"""Collaborative graph editing driving case.

Several replicas concurrently edit a shared graph while partitioned, then heal and
reconcile by anti-entropy (pairwise state merge = set union). This exercises the
proposal's core claims directly:

  * equivalent concurrent edits (the "shared" ops) converge to the SAME element
    with no coordination (alignment), whereas a naive local-id graph duplicates
    them once per replica;
  * after healing, all replicas reach an identical state (strong eventual
    consistency under partition + reconnect);
  * the converged graph never violates referential integrity or acyclicity.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..decentral.baselines import NaiveLocalIDGraph
from ..decentral.network_sim import NetworkSim
from ..graph_crdt import SemanticGraphCRDT
from ..hashing import h_edge, h_input, h_output


# --------------------------------------------------------------------------- #
# Semantic replicas
# --------------------------------------------------------------------------- #
def _semantic_replica(idx: int, n_in: int, n_out: int) -> SemanticGraphCRDT:
    g = SemanticGraphCRDT(f"R{idx}")
    g.seed(n_in, n_out)
    for i in range(n_in):
        for j in range(n_out):
            g.add_edge(h_input(i), h_output(j), 0.5)
    return g


def _apply_shared_semantic(g: SemanticGraphCRDT, shared_pairs: List[Tuple[int, int]]):
    # split the same seed edges on every replica -> identical (aligned) node ids
    for (i, j) in shared_pairs:
        eid = h_edge(h_input(i), h_output(j))
        if g.edges.contains(eid):
            g.split_edge(eid)


def _apply_private_semantic(g: SemanticGraphCRDT, n_private: int, rng: random.Random):
    for _ in range(n_private):
        edges = sorted(g.active_edges(), key=lambda t: t[0])
        if not edges:
            return
        g.split_edge(rng.choice(edges)[0])


def _delta_units(src: SemanticGraphCRDT, dst: SemanticGraphCRDT) -> int:
    na, ta = src.nodes.delta_to(dst.nodes)
    ea, tea = src.edges.delta_to(dst.edges)
    return (sum(len(v) for v in na.values()) + len(ta)
            + sum(len(v) for v in ea.values()) + len(tea))


def _anti_entropy(reps, net: NetworkSim, max_rounds: int = 60) -> None:
    for _ in range(max_rounds):
        before = [r.state_signature() for r in reps]
        for i, r in enumerate(reps):
            for j in net.neighbors(i):
                net.record_transfer(_delta_units(reps[j], r))
                r.merge(reps[j])
        if [r.state_signature() for r in reps] == before:
            break


@dataclass
class CollabResult:
    n_replicas: int
    converged_after_heal: bool
    diverged_during_partition: bool
    total_hidden: int
    ref_violations: int
    cycles: int
    comm_units: int
    naive_total_hidden: int = 0

    @property
    def duplication_factor(self) -> float:
        return self.naive_total_hidden / max(1, self.total_hidden)


def run_collaborative_editing(
    n_replicas: int = 4,
    shared_pairs: Optional[List[Tuple[int, int]]] = None,
    n_private: int = 3,
    n_in: int = 3,
    n_out: int = 2,
    partition_groups: Optional[List[List[int]]] = None,
    seed: int = 0,
) -> CollabResult:
    shared_pairs = shared_pairs if shared_pairs is not None else [(0, 0), (1, 0), (2, 1)]
    partition_groups = partition_groups or [
        list(range(0, n_replicas // 2)),
        list(range(n_replicas // 2, n_replicas)),
    ]
    base = random.Random(seed)

    # phase A: concurrent local editing (no communication)
    reps = [_semantic_replica(i, n_in, n_out) for i in range(n_replicas)]
    for i, r in enumerate(reps):
        _apply_shared_semantic(r, shared_pairs)
        _apply_private_semantic(r, n_private, random.Random(seed * 100 + i))

    # phase B: partitioned reconciliation -> groups converge internally only
    net = NetworkSim(n_replicas, base, topology="complete")
    net.partition(partition_groups)
    _anti_entropy(reps, net)
    sigs = [r.state_signature() for r in reps]
    diverged = len(set(sigs)) > 1            # cross-group replicas still differ

    # phase C: heal -> full convergence
    net.heal()
    _anti_entropy(reps, net)
    sigs = [r.state_signature() for r in reps]
    converged = len(set(sigs)) == 1

    merged = reps[0]
    total_hidden = len(merged.to_phenotype().hidden)
    ref_viol = max(r.referential_violations() for r in reps)
    cyc = any(r.has_cycle() for r in reps)

    # naive baseline on the identical workload (alignment contrast)
    naive_hidden = _run_naive_collab(n_replicas, shared_pairs, n_private, n_in, n_out, seed)

    return CollabResult(
        n_replicas=n_replicas,
        converged_after_heal=converged,
        diverged_during_partition=diverged,
        total_hidden=total_hidden,
        ref_violations=ref_viol,
        cycles=int(cyc),
        comm_units=net.units_transferred,
        naive_total_hidden=naive_hidden,
    )


# --------------------------------------------------------------------------- #
# Naive baseline
# --------------------------------------------------------------------------- #
def _naive_replica(idx: int, n_in: int, n_out: int) -> NaiveLocalIDGraph:
    g = NaiveLocalIDGraph(f"R{idx}")
    g.seed(n_in, n_out)
    for i in range(n_in):
        for j in range(n_out):
            g.add_edge(("in", i), ("out", j), 0.5)
    return g


def _run_naive_collab(n_replicas, shared_pairs, n_private, n_in, n_out, seed) -> int:
    reps = [_naive_replica(i, n_in, n_out) for i in range(n_replicas)]
    for i, r in enumerate(reps):
        for (a, b) in shared_pairs:
            r.split_edge((("in", a), ("out", b)))
        rng = random.Random(seed * 100 + i)
        for _ in range(n_private):
            edges = r.active_edges_sorted()
            if edges:
                r.split_edge(rng.choice(edges))
    m = reps[0]
    for r in reps[1:]:
        m.merge(r)
    return m.n_hidden


def alignment_scaling(replica_counts, n_shared=5, n_in=4, n_out=2):
    """Shared-only workload: semantic stays flat (= n_shared); naive grows ~ R*n_shared."""
    distinct = [(i, j) for i in range(n_in) for j in range(n_out)]
    shared = distinct[:n_shared]
    sem, nai = [], []
    for R in replica_counts:
        reps = [_semantic_replica(i, n_in, n_out) for i in range(R)]
        for r in reps:
            _apply_shared_semantic(r, shared)
        m = reps[0].copy()
        for r in reps[1:]:
            m.merge(r)
        sem.append(len(m.to_phenotype().hidden))
        nai.append(_run_naive_collab(R, shared, 0, n_in, n_out, 0))
    return sem, nai
