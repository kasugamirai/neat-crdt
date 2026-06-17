"""Benchmark the NumPy vs MLX backends on the phenotype forward pass.

Run on macOS arm64 (with `pip install mlx`) to see Apple-Silicon acceleration:

    python experiments/bench_backend.py

NEAT phenotypes are small, so NumPy usually wins at tiny sizes; MLX pulls ahead as
the network and batch grow. The forward pass is backend-agnostic, so the same
genome runs on either backend unchanged.
"""

from __future__ import annotations

import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from neat_crdt.graph_crdt import SemanticGraphCRDT
from neat_crdt.hashing import h_input, h_output
from neat_crdt.nn.network import network_from_crdt


def _grow(n_in, n_out, n_hidden, seed=0) -> SemanticGraphCRDT:
    rng = random.Random(seed)
    g = SemanticGraphCRDT("B")
    g.seed(n_in, n_out)
    ins = [h_input(i) for i in range(n_in)]
    outs = [h_output(j) for j in range(n_out)]
    for s in ins:
        for d in outs:
            g.add_edge(s, d, rng.gauss(0, 1))
    for _ in range(n_hidden):
        e = rng.choice(g.active_edges())[0]
        g.split_edge(e)
    return g


def _bench(backend_name, g, batch, iters=200):
    net = network_from_crdt(g, backend_name=backend_name)
    X = np.random.default_rng(0).uniform(-1, 1, size=(batch, len(g.to_phenotype().inputs)))
    net.forward(X)  # warmup
    t = time.time()
    for _ in range(iters):
        net.forward(X)
    return (time.time() - t) / iters * 1e3  # ms/forward


def main() -> None:
    backends = ["numpy"]
    try:
        import mlx.core  # noqa: F401
        backends.append("mlx")
    except Exception:
        print("(mlx not available -- install on macOS arm64 to compare)")

    print(f"{'config':>22} | " + " | ".join(f"{b:>10}" for b in backends))
    for (n_in, n_out, n_hidden, batch) in [
        (2, 1, 1, 4),         # XOR-scale
        (4, 1, 5, 64),
        (16, 4, 40, 256),
        (32, 8, 120, 1024),   # large
    ]:
        g = _grow(n_in, n_out, n_hidden)
        label = f"in{n_in} h{n_hidden} b{batch}"
        times = [f"{_bench(b, g, batch):10.3f}" for b in backends]
        print(f"{label:>22} | " + " | ".join(times) + "  (ms/forward)")


if __name__ == "__main__":
    main()
