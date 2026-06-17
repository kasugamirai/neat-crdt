"""XOR -- the canonical NEAT sanity task (requires a hidden unit)."""

from __future__ import annotations

import numpy as np

from .base import Task

_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=float)
_Y = np.array([0.0, 1.0, 1.0, 0.0], dtype=float)


class XORTask(Task):
    name = "xor"
    n_inputs = 2
    n_outputs = 1
    hidden_activation = "tanh"
    output_activation = "sigmoid"
    max_fitness = 4.0

    def evaluate(self, net) -> float:
        # Standard neat-python convention: fitness = 4 - sum of squared errors.
        y = np.asarray(net.forward(_X)).reshape(-1)
        sse = float(np.sum((y - _Y) ** 2))
        return 4.0 - sse

    def correct(self, net) -> int:
        y = np.asarray(net.forward(_X)).reshape(-1)
        return int(np.sum(np.abs(y - _Y) < 0.5))

    def solved(self, fitness: float) -> bool:
        return fitness >= 3.9
