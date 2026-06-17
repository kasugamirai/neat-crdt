"""Hyper-parameters for (centralized and decentralized) NEAT."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NEATConfig:
    # population
    pop_size: int = 150
    max_generations: int = 150
    use_bias: bool = True

    # weights
    weight_init_std: float = 1.0
    weight_perturb_std: float = 0.45
    weight_cap: float = 8.0
    p_perturb: float = 0.9          # per-gene prob of weight perturbation
    p_reset: float = 0.08           # given perturb, prob of full reset

    # structural mutation
    p_add_conn: float = 0.12
    p_add_node: float = 0.05
    add_conn_tries: int = 20

    # speciation / compatibility
    c_disjoint: float = 1.0
    c_weight: float = 0.5
    compat_threshold: float = 1.0
    target_species: int = 7         # adaptively nudge threshold toward this
    species_elitism: int = 2        # copy top-k of each species unchanged
    survival_rate: float = 0.5      # fraction of a species allowed to reproduce
    stagnation: int = 20            # generations before a species is culled

    # reproduction
    elitism: int = 2                # global elite genomes copied each gen
    crossover_rate: float = 0.75

    seed: int = 0
