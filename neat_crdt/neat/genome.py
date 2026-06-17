"""A genome is a view over a Semantic Graph CRDT.

Crucially, a genome carries *no* innovation numbers. The identity of every gene
(node/edge) is its content-addressed semantic id, so "the same structural gene"
is literally the same key on every replica -- alignment for crossover and
speciation is a dictionary lookup, not a global registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from ..graph_crdt import SemanticGraphCRDT
from ..hashing import EID
from ..nn.network import network_from_crdt


@dataclass
class Genome:
    g: SemanticGraphCRDT
    fitness: float = 0.0
    adjusted_fitness: float = 0.0

    # ---- structural views -------------------------------------------------- #
    def edge_weights(self) -> Dict[EID, float]:
        return {eid: w for (eid, _s, _d, w) in self.g.active_edges()}

    @property
    def n_connections(self) -> int:
        return len(self.g.active_edges())

    @property
    def n_nodes(self) -> int:
        return len(self.g.to_phenotype().nodes)

    @property
    def n_hidden(self) -> int:
        return len(self.g.to_phenotype().hidden)

    # ---- phenotype --------------------------------------------------------- #
    def network(self, task, backend_name: str = "numpy"):
        return network_from_crdt(
            self.g,
            backend_name=backend_name,
            hidden_activation=task.hidden_activation,
            output_activation=task.output_activation,
        )

    def copy(self) -> "Genome":
        return Genome(self.g.copy(), self.fitness, self.adjusted_fitness)


def minimal_genome(task, rng, cfg, owner: str = "C") -> Genome:
    """Fully-connected inputs(+bias) -> outputs with random weights (classic NEAT)."""
    g = SemanticGraphCRDT(owner)
    g.seed(task.n_inputs, task.n_outputs, bias=cfg.use_bias)
    ph = g.to_phenotype()
    srcs = list(ph.inputs) + ([ph.bias] if ph.bias is not None else [])
    for s in srcs:
        for d in ph.outputs:
            g.add_edge(s, d, rng.gauss(0.0, cfg.weight_init_std))
    return Genome(g)
