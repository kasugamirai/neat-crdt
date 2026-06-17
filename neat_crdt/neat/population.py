"""Population, speciation, and reproduction (shared by centralized/decentralized)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional

from .config import NEATConfig
from .crossover import compatibility_distance, crossover
from .genome import Genome, minimal_genome
from .mutations import mutate


@dataclass
class Species:
    rep: Genome
    members: List[Genome] = field(default_factory=list)
    best_fitness: float = -1e18
    last_improved: int = 0


class Population:
    def __init__(self, task, cfg: NEATConfig, rng: Optional[random.Random] = None,
                 owner: str = "C"):
        self.task = task
        self.cfg = cfg
        self.rng = rng or random.Random(cfg.seed)
        self.owner = owner
        self.generation = 0
        self.species: List[Species] = []
        self.genomes: List[Genome] = [
            minimal_genome(task, self.rng, cfg, owner) for _ in range(cfg.pop_size)
        ]
        self.best: Optional[Genome] = None

    # ------------------------------------------------------------------ #
    def evaluate(self, backend_name: str = "numpy") -> None:
        for gm in self.genomes:
            net = gm.network(self.task, backend_name)
            gm.fitness = float(self.task.evaluate(net))
        gen_best = max(self.genomes, key=lambda g: g.fitness)
        if self.best is None or gen_best.fitness > self.best.fitness:
            self.best = gen_best.copy()

    # ------------------------------------------------------------------ #
    def speciate(self) -> None:
        # keep last reps for stability; reset members
        reps = [Species(rep=s.rep, best_fitness=s.best_fitness,
                        last_improved=s.last_improved) for s in self.species]
        for gm in self.genomes:
            placed = False
            for sp in reps:
                if compatibility_distance(gm, sp.rep, self.cfg) < self.cfg.compat_threshold:
                    sp.members.append(gm)
                    placed = True
                    break
            if not placed:
                reps.append(Species(rep=gm, members=[gm]))
        self.species = [s for s in reps if s.members]
        # refresh representatives + track stagnation
        for sp in self.species:
            sp.rep = self.rng.choice(sp.members)
            top = max(m.fitness for m in sp.members)
            if top > sp.best_fitness + 1e-9:
                sp.best_fitness = top
                sp.last_improved = self.generation
        self._adapt_threshold()

    def _adapt_threshold(self) -> None:
        n = len(self.species)
        if n < self.cfg.target_species:
            self.cfg.compat_threshold = max(0.3, self.cfg.compat_threshold - 0.1)
        elif n > self.cfg.target_species:
            self.cfg.compat_threshold += 0.1

    # ------------------------------------------------------------------ #
    def reproduce(self) -> None:
        cfg = self.cfg
        # cull stagnant species (but always keep the best two)
        ranked = sorted(self.species, key=lambda s: s.best_fitness, reverse=True)
        keep = set(id(s) for s in ranked[:2])
        alive = [s for s in self.species
                 if id(s) in keep
                 or (self.generation - s.last_improved) <= cfg.stagnation]
        if alive:
            self.species = alive

        # fitness sharing -> per-species adjusted sum (== mean fitness, shifted +)
        all_fit = [m.fitness for s in self.species for m in s.members]
        shift = -min(all_fit) + 1e-6 if all_fit and min(all_fit) < 0 else 0.0
        sums = []
        for s in self.species:
            adj = [(m.fitness + shift) / len(s.members) for m in s.members]
            sums.append(sum(adj))
        total = sum(sums) or 1.0

        next_gen: List[Genome] = []
        # global elites
        for gm in sorted(self.genomes, key=lambda g: g.fitness, reverse=True)[: cfg.elitism]:
            next_gen.append(gm.copy())

        for s, ssum in zip(self.species, sums):
            quota = int(round(cfg.pop_size * ssum / total))
            members = sorted(s.members, key=lambda g: g.fitness, reverse=True)
            # species elitism
            for gm in members[: cfg.species_elitism]:
                if len(next_gen) < cfg.pop_size:
                    next_gen.append(gm.copy())
                    quota -= 1
            n_survivors = max(1, int(len(members) * cfg.survival_rate))
            pool = members[:n_survivors]
            for _ in range(max(0, quota)):
                if len(next_gen) >= cfg.pop_size:
                    break
                if len(pool) >= 2 and self.rng.random() < cfg.crossover_rate:
                    p1, p2 = self.rng.sample(pool, 2)
                    if p2.fitness > p1.fitness:
                        p1, p2 = p2, p1
                    child = crossover(p1, p2, self.rng)
                else:
                    child = self.rng.choice(pool).copy()
                mutate(child, self.rng, cfg)
                next_gen.append(child)

        # pad/trim
        while len(next_gen) < cfg.pop_size:
            child = self.rng.choice(self.genomes).copy()
            mutate(child, self.rng, cfg)
            next_gen.append(child)
        self.genomes = next_gen[: cfg.pop_size]
        self.generation += 1

    # ------------------------------------------------------------------ #
    def stats(self) -> dict:
        fits = [g.fitness for g in self.genomes]
        return {
            "generation": self.generation,
            "best_fitness": max(fits),
            "mean_fitness": sum(fits) / len(fits),
            "n_species": len(self.species),
            "best_nodes": self.best.n_nodes if self.best else 0,
            "best_conns": self.best.n_connections if self.best else 0,
            "best_hidden": self.best.n_hidden if self.best else 0,
        }
