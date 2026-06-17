"""Decentralized (island-model) NEAT over the simulated network.

K replicas each evolve a sub-population and periodically migrate their best
genomes to currently-connected neighbours. Migration carries genomes as graph
CRDTs; because gene identity is content-addressed, innovations made independently
on different islands align for free -- there is no global innovation registry and
no coordinator. Partitions simply suspend migration across the cut; after healing,
migration resumes and aligns perfectly (verified separately against the naive
local-id baseline).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from statistics import mean
from typing import Callable, Dict, List, Optional

from ..neat.config import NEATConfig
from ..neat.genome import Genome
from .network_sim import NetworkSim
from .replica import EvoReplica


@dataclass
class DecentralResult:
    history: List[dict] = field(default_factory=list)
    best: Optional[Genome] = None
    n_replicas: int = 0
    comm_units: int = 0
    solved_generation: Optional[int] = None
    task_name: str = ""

    @property
    def best_fitness(self) -> float:
        return self.best.fitness if self.best else float("nan")


def run_decentralized_neat(
    task,
    cfg: NEATConfig,
    n_replicas: int = 4,
    network: Optional[NetworkSim] = None,
    sync_interval: int = 5,
    migration_k: int = 2,
    schedule: Optional[Dict[int, Callable[[NetworkSim], None]]] = None,
    backend_name: str = "numpy",
    verbose: bool = False,
    early_stop: bool = False,
    island_pop: Optional[int] = None,
) -> DecentralResult:
    # default: conserve total compute by splitting the population across islands.
    # island_pop overrides this to a fixed per-island size (for scalability runs).
    local_pop = island_pop if island_pop else max(10, cfg.pop_size // n_replicas)
    lcfg = replace(cfg, pop_size=local_pop)
    base = cfg.seed
    reps = [EvoReplica(i, task, lcfg, base * 1000 + i) for i in range(n_replicas)]
    net = network or NetworkSim(n_replicas, random.Random(base), topology="ring")
    schedule = schedule or {}

    result = DecentralResult(n_replicas=n_replicas, task_name=task.name)
    global_best: Optional[Genome] = None

    for gen in range(cfg.max_generations):
        if gen in schedule:
            schedule[gen](net)

        for r in reps:
            r.round_eval(backend_name)

        gb = max(reps, key=lambda r: r.best.fitness).best
        if global_best is None or gb.fitness > global_best.fitness:
            global_best = gb.copy()

        per = [r.best.fitness for r in reps]
        result.history.append({
            "generation": gen,
            "global_best": gb.fitness,
            "mean_replica_best": mean(per),
            "min_replica_best": min(per),
            "per_replica_best": per,
            "comm_units": net.units_transferred,
            "n_groups": len(net.partition_groups()),
        })
        if verbose:
            print(f"gen {gen:3d} | global {gb.fitness:.4f} | mean {mean(per):.4f} "
                  f"| groups {len(net.partition_groups())} | comm {net.units_transferred}")

        if result.solved_generation is None and task.solved(gb.fitness):
            result.solved_generation = gen
            if early_stop:
                break

        for r in reps:
            r.round_reproduce()

        # migration to currently-connected neighbours
        if gen > 0 and gen % sync_interval == 0:
            outbox = {r.idx: r.emit(migration_k) for r in reps}
            for r in reps:
                for j in net.neighbors(r.idx):
                    migs = outbox.get(j, [])
                    if migs:
                        r.receive([m.copy() for m in migs])
                        net.record_transfer(sum(m.n_connections + m.n_hidden for m in migs))
            for r in reps:
                r.integrate()
        net.tick()

    result.best = global_best
    result.comm_units = net.units_transferred
    return result


# ---- convenience partition-schedule builders ----------------------------- #
def split_then_heal(split_gen: int, heal_gen: int, groups: List[List[int]]):
    """Return a schedule dict: partition at split_gen, heal at heal_gen."""
    return {
        split_gen: (lambda net, g=groups: net.partition(g)),
        heal_gen: (lambda net: net.heal()),
    }
