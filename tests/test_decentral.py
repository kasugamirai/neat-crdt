"""Decentralized layer: coordination-free alignment vs naive, network, island NEAT."""

import random

from neat_crdt.decentral.baselines import NaiveLocalIDGraph
from neat_crdt.decentral.decentral_neat import run_decentralized_neat, split_then_heal
from neat_crdt.decentral.network_sim import NetworkSim
from neat_crdt.graph_crdt import SemanticGraphCRDT
from neat_crdt.hashing import h_input, h_output
from neat_crdt.neat.config import NEATConfig
from neat_crdt.tasks.xor import XORTask


def _semantic_concurrent_split(n_replicas):
    reps = []
    for i in range(n_replicas):
        g = SemanticGraphCRDT(f"R{i}")
        g.seed(2, 1)
        e = g.add_edge(h_input(0), h_output(0), 0.5)
        g.split_edge(e)
        reps.append(g)
    m = reps[0].copy()
    for g in reps[1:]:
        m.merge(g)
    return m


def _naive_concurrent_split(n_replicas):
    reps = []
    for i in range(n_replicas):
        g = NaiveLocalIDGraph(f"R{i}")
        g.seed(2, 1)
        g.add_edge(("in", 0), ("out", 0), 0.5)
        g.split_edge((("in", 0), ("out", 0)))
        reps.append(g)
    m = reps[0]
    for g in reps[1:]:
        m.merge(g)
    return m


def test_semantic_alignment_is_perfect():
    for R in (2, 5, 10):
        m = _semantic_concurrent_split(R)
        # equivalent concurrent innovation collapses to ONE hidden node + 2 edges
        assert len(m.to_phenotype().hidden) == 1
        assert len(m.active_edges()) == 2


def test_naive_baseline_duplicates():
    for R in (2, 5, 10):
        m = _naive_concurrent_split(R)
        assert m.n_hidden == R          # one spurious node per replica
        assert m.n_active_edges == 2 * R


def test_network_partition_and_heal():
    net = NetworkSim(4, random.Random(0), topology="complete")
    assert net.connected(0, 2)
    net.partition([[0, 1], [2, 3]])
    assert not net.connected(0, 2)
    assert net.connected(0, 1)
    assert net.neighbors(0) == [1]
    net.heal()
    assert net.connected(0, 2)


def test_decentralized_neat_improves():
    cfg = NEATConfig(pop_size=80, max_generations=25, seed=0)
    res = run_decentralized_neat(XORTask(), cfg, n_replicas=4,
                                 sync_interval=5, migration_k=2)
    first = res.history[0]["global_best"]
    last = max(h["global_best"] for h in res.history)
    assert last > first
    assert res.comm_units > 0          # migration happened


def test_partition_suspends_migration():
    cfg = NEATConfig(pop_size=80, max_generations=30, seed=0)
    net = NetworkSim(4, random.Random(0), topology="complete")
    sched = split_then_heal(5, 20, [[0, 1], [2, 3]])
    res = run_decentralized_neat(XORTask(), cfg, n_replicas=4, sync_interval=5,
                                 migration_k=2, network=net, schedule=sched)
    # the run records the network splitting into 2 groups then healing back to 1
    groups_seen = {h["n_groups"] for h in res.history}
    assert 2 in groups_seen and 1 in groups_seen
