"""Crossover and compatibility distance via shared semantic identity.

Because genes are keyed by content-addressed identity, matching genes between two
genomes are exactly the genes whose edge ids are equal -- this is NEAT's
innovation-number matching, obtained with no global counter. Disjoint/excess
genes are simply the symmetric difference of the id sets.
"""

from __future__ import annotations

from statistics import mean

from .genome import Genome


def compatibility_distance(a: Genome, b: Genome, cfg) -> float:
    wa = a.edge_weights()
    wb = b.edge_weights()
    ka, kb = set(wa), set(wb)
    matching = ka & kb
    non_matching = len(ka ^ kb)          # disjoint + excess (no ordering needed)
    n = max(len(ka), len(kb), 1)
    wdiff = mean(abs(wa[e] - wb[e]) for e in matching) if matching else 0.0
    return cfg.c_disjoint * non_matching / n + cfg.c_weight * wdiff


def crossover(fitter: Genome, other: Genome, rng) -> Genome:
    """Produce a child. `fitter` supplies topology; matching genes mix weights.

    Both parents share one owner replica id (centralized lineage), so writing a
    matched weight overrides via LWW rather than averaging across replicas.
    """
    child_g = fitter.g.copy()
    other_w = other.edge_weights()
    for (eid, _s, _d, w) in fitter.g.active_edges():
        if eid in other_w and rng.random() < 0.5:
            child_g.set_weight(eid, other_w[eid])
        # disabled-gene inheritance: if disabled in either parent, sometimes keep off
        if eid in other_w and not _enabled_in(other, eid) and rng.random() < 0.75:
            child_g.set_enabled(eid, False)
    return Genome(child_g)


def _enabled_in(genome: Genome, eid) -> bool:
    fl = genome.g.enabled.get(eid)
    return fl.value if fl else True
