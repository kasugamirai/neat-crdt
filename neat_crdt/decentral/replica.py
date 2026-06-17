"""An evolutionary replica (island) for decentralized NEAT."""

from __future__ import annotations

import random
from typing import List, Set

from ..hashing import EID
from ..neat.config import NEATConfig
from ..neat.genome import Genome
from ..neat.population import Population


class EvoReplica:
    def __init__(self, idx: int, task, cfg: NEATConfig, seed: int):
        self.idx = idx
        self.id = f"R{idx}"
        self.task = task
        self.cfg = cfg
        self.pop = Population(task, cfg, random.Random(seed), owner=self.id)
        self.inbox: List[Genome] = []

    # ---- evolutionary round ----------------------------------------------- #
    def round_eval(self, backend_name: str = "numpy") -> None:
        self.pop.evaluate(backend_name)
        self.pop.speciate()

    def round_reproduce(self) -> None:
        self.pop.reproduce()

    @property
    def best(self) -> Genome:
        return self.pop.best

    # ---- migration -------------------------------------------------------- #
    def emit(self, k: int) -> List[Genome]:
        top = sorted(self.pop.genomes, key=lambda g: g.fitness, reverse=True)[:k]
        return [g.copy() for g in top]

    def receive(self, migrants: List[Genome]) -> None:
        self.inbox.extend(migrants)

    def integrate(self) -> None:
        """Replace the worst local genomes with reanchored migrants.

        Reanchoring re-homes weights to this replica's slot so a migrant keeps its
        phenotype rather than being averaged in -- yet its content-addressed gene
        ids still align with local genes for free.
        """
        if not self.inbox:
            return
        migrants = []
        for m in self.inbox:
            g = Genome(m.g.reanchor(self.id))
            g.fitness = m.fitness
            migrants.append(g)
        self.inbox = []
        keep = sorted(self.pop.genomes, key=lambda g: g.fitness, reverse=True)
        keep = keep[: max(1, len(keep) - len(migrants))]
        self.pop.genomes = keep + migrants

    # ---- structural namespace (for convergence/alignment metrics) --------- #
    def gene_ids(self) -> Set[EID]:
        ids: Set[EID] = set()
        for g in self.pop.genomes:
            ph = g.g.to_phenotype()
            ids.update(ph.hidden)
            ids.update(eid for (eid, _s, _d, _w) in g.g.active_edges())
        return ids
