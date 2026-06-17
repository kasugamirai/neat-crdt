"""Centralized NEAT driver (the baseline for the decentralized variant)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional

from .config import NEATConfig
from .genome import Genome
from .population import Population


@dataclass
class NEATResult:
    history: List[dict] = field(default_factory=list)
    best: Optional[Genome] = None
    solved_generation: Optional[int] = None
    task_name: str = ""

    @property
    def best_fitness(self) -> float:
        return self.best.fitness if self.best else float("nan")


def run_neat(task, cfg: NEATConfig, rng=None, backend_name: str = "numpy",
             verbose: bool = False) -> NEATResult:
    rng = rng or random.Random(cfg.seed)
    pop = Population(task, cfg, rng)
    result = NEATResult(task_name=task.name)

    for _ in range(cfg.max_generations):
        pop.evaluate(backend_name)
        pop.speciate()
        st = pop.stats()
        result.history.append(st)
        if verbose:
            print(f"gen {st['generation']:3d} | best {st['best_fitness']:.4f} "
                  f"| species {st['n_species']:2d} | nodes {st['best_nodes']} "
                  f"conns {st['best_conns']}")
        if result.solved_generation is None and task.solved(st["best_fitness"]):
            result.solved_generation = st["generation"]
            result.best = pop.best
            break
        pop.reproduce()

    result.best = pop.best
    return result
