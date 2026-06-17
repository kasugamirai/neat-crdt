"""Build and evaluate a phenotype network from a Semantic Graph CRDT.

The phenotype is acyclic by construction (the CRDT's active view resolves
cycles), so a single Kahn topological sort gives a valid evaluation order and the
forward pass is a plain feed-forward sweep -- vectorized across the input batch.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Tuple

from ..graph_crdt import Phenotype, SemanticGraphCRDT
from ..hashing import EID
from .backend import activation_fn, get_backend


class FeedForwardNetwork:
    def __init__(
        self,
        phenotype: Phenotype,
        backend=None,
        hidden_activation: str = "tanh",
        output_activation: str = "sigmoid",
    ):
        self.backend = backend or get_backend("numpy")
        self.ph = phenotype
        self.h_act = activation_fn(self.backend, hidden_activation)
        self.o_act = activation_fn(self.backend, output_activation)

        self.incoming: Dict[EID, List[Tuple[EID, float]]] = defaultdict(list)
        for (s, d, w) in phenotype.connections:
            self.incoming[d].append((s, w))
        self.order = self._toposort()

    # ------------------------------------------------------------------ #
    def _toposort(self) -> List[EID]:
        nodes = set(self.ph.nodes)
        adj: Dict[EID, List[EID]] = defaultdict(list)
        indeg: Dict[EID, int] = {n: 0 for n in nodes}
        for (s, d, _w) in self.ph.connections:
            if s in nodes and d in nodes:
                adj[s].append(d)
                indeg[d] += 1
        # sources first; deterministic by EID for reproducibility
        q = deque(sorted((n for n in nodes if indeg[n] == 0)))
        order: List[EID] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in sorted(adj[u]):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        # any leftover (shouldn't happen: graph is acyclic) appended deterministically
        order += sorted(n for n in nodes if n not in set(order))
        return order

    # ------------------------------------------------------------------ #
    def forward(self, X):
        """X: array-like of shape [batch, n_inputs]. Returns [batch, n_outputs]."""
        bk = self.backend
        X = bk.asarray(X)
        batch = X.shape[0]
        inputs = self.ph.inputs
        in_index = {nid: k for k, nid in enumerate(inputs)}
        out_set = set(self.ph.outputs)

        values: Dict[EID, object] = {}
        for k, nid in enumerate(inputs):
            values[nid] = X[:, k]
        if self.ph.bias is not None:
            values[self.ph.bias] = bk.ones(batch)

        for node in self.order:
            if node in in_index or node is self.ph.bias:
                continue  # value already set
            acc = bk.zeros(batch)
            for (src, w) in self.incoming.get(node, ()):
                sv = values.get(src)
                if sv is not None:
                    acc = acc + sv * bk.asarray(w)
            values[node] = self.o_act(acc) if node in out_set else self.h_act(acc)

        cols = []
        for nid in self.ph.outputs:
            v = values.get(nid)
            cols.append(v if v is not None else bk.zeros(batch))
        return bk.stack_cols(cols)

    # complexity descriptors (used in metrics/plots)
    @property
    def n_nodes(self) -> int:
        return len(self.ph.nodes)

    @property
    def n_connections(self) -> int:
        return len(self.ph.connections)

    @property
    def n_hidden(self) -> int:
        return len(self.ph.hidden)


def network_from_crdt(
    g: SemanticGraphCRDT,
    backend_name: str = "numpy",
    hidden_activation: str = "tanh",
    output_activation: str = "sigmoid",
) -> FeedForwardNetwork:
    return FeedForwardNetwork(
        g.to_phenotype(),
        backend=get_backend(backend_name),
        hidden_activation=hidden_activation,
        output_activation=output_activation,
    )
