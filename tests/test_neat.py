"""Fast smoke tests for the NEAT core (not the full XOR solve)."""

import random

from neat_crdt.neat.config import NEATConfig
from neat_crdt.neat.crossover import compatibility_distance, crossover
from neat_crdt.neat.genome import minimal_genome
from neat_crdt.neat.neat import run_neat
from neat_crdt.tasks.xor import XORTask


def test_minimal_genome_shape():
    cfg = NEATConfig()
    g = minimal_genome(XORTask(), random.Random(0), cfg)
    # 2 inputs + bias + 1 output fully connected -> 3 edges, 0 hidden
    assert g.n_hidden == 0
    assert g.n_connections == 3


def test_compatibility_and_crossover_align_by_id():
    cfg = NEATConfig()
    rng = random.Random(0)
    a = minimal_genome(XORTask(), rng, cfg)
    b = a.copy()
    # identical structure -> distance is purely weight-based and small
    assert compatibility_distance(a, b, cfg) >= 0.0
    child = crossover(a, b, rng)
    # child shares the parents' (content-addressed) gene ids
    assert set(child.edge_weights()) == set(a.edge_weights())


def test_neat_improves_fitness():
    cfg = NEATConfig(pop_size=60, max_generations=25, seed=0)
    res = run_neat(XORTask(), cfg, rng=random.Random(0))
    first = res.history[0]["best_fitness"]
    last = max(h["best_fitness"] for h in res.history)
    assert last > first  # evolution makes progress
    assert res.best is not None
