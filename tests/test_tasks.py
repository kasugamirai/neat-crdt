"""Driving cases: cart-pole control + collaborative graph editing."""

import random

from neat_crdt.neat.config import NEATConfig
from neat_crdt.neat.neat import run_neat
from neat_crdt.tasks.cartpole import CartPoleTask
from neat_crdt.tasks.graph_edit import alignment_scaling, run_collaborative_editing


def test_cartpole_runs_and_learns():
    task = CartPoleTask(episodes=4, max_steps=300, seed=0)
    cfg = NEATConfig(pop_size=40, max_generations=8, seed=0)
    res = run_neat(task, cfg, rng=random.Random(0))
    best = max(h["best_fitness"] for h in res.history)
    assert best > res.history[0]["mean_fitness"]   # improves over the initial pop
    assert 0.0 <= best <= task.max_steps


def test_collaborative_editing_converges_and_aligns():
    r = run_collaborative_editing(n_replicas=6, n_private=3, seed=1)
    assert r.converged_after_heal is True          # SEC under partition+reconnect
    assert r.diverged_during_partition is True     # partition really isolates groups
    assert r.ref_violations == 0
    assert r.cycles == 0
    assert r.naive_total_hidden > r.total_hidden    # naive duplicates innovations


def test_alignment_scaling_semantic_flat_naive_linear():
    Rs = [1, 2, 4, 8]
    sem, nai = alignment_scaling(Rs, n_shared=5, n_in=4, n_out=2)
    assert sem == [5, 5, 5, 5]                      # coordination-free: always aligned
    assert nai == [5, 10, 20, 40]                   # naive: one duplicate per replica
