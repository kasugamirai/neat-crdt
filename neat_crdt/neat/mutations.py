"""Structural and weight mutations operating directly on a genome's graph CRDT."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from ..hashing import EID, h_edge
from .genome import Genome


def _clamp(x: float, cap: float) -> float:
    return max(-cap, min(cap, x))


def _reaches(adj: Dict[EID, List[EID]], start: EID, target: EID) -> bool:
    stack, seen = [start], set()
    while stack:
        cur = stack.pop()
        if cur == target:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(adj.get(cur, ()))
    return False


def mutate_weights(genome: Genome, rng, cfg) -> None:
    for (eid, _s, _d, w) in genome.g.active_edges():
        if rng.random() < cfg.p_perturb:
            if rng.random() < cfg.p_reset:
                neww = rng.gauss(0.0, cfg.weight_init_std)
            else:
                neww = w + rng.gauss(0.0, cfg.weight_perturb_std)
            genome.g.set_weight(eid, _clamp(neww, cfg.weight_cap))


def add_connection(genome: Genome, rng, cfg) -> bool:
    """Add a feed-forward connection that does not create a cycle."""
    g = genome.g
    ph = g.to_phenotype()
    srcs = list(ph.inputs) + ([ph.bias] if ph.bias is not None else []) + list(ph.hidden)
    dsts = list(ph.hidden) + list(ph.outputs)
    if not srcs or not dsts:
        return False

    adj: Dict[EID, List[EID]] = defaultdict(list)
    present_edges = set()
    for (s, d, _w) in ph.connections:
        adj[s].append(d)
        present_edges.add((s, d))

    for _ in range(cfg.add_conn_tries):
        s = rng.choice(srcs)
        d = rng.choice(dsts)
        if s == d or (s, d) in present_edges:
            continue
        if _reaches(adj, d, s):   # would close a cycle
            continue
        g.add_edge(s, d, rng.gauss(0.0, cfg.weight_init_std))
        return True
    return False


def add_node(genome: Genome, rng, cfg) -> bool:
    """NEAT add-node: split a random active edge."""
    edges = genome.g.active_edges()
    if not edges:
        return False
    eid, _s, _d, _w = rng.choice(edges)
    genome.g.split_edge(eid)
    return True


def mutate(genome: Genome, rng, cfg) -> None:
    if rng.random() < cfg.p_add_node:
        add_node(genome, rng, cfg)
    if rng.random() < cfg.p_add_conn:
        add_connection(genome, rng, cfg)
    mutate_weights(genome, rng, cfg)
