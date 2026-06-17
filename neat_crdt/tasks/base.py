"""Task interface for neuroevolution driving cases."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Task(ABC):
    name: str = "task"
    n_inputs: int = 1
    n_outputs: int = 1
    hidden_activation: str = "tanh"
    output_activation: str = "sigmoid"
    max_fitness: float = 1.0

    @abstractmethod
    def evaluate(self, net) -> float:
        """Return a fitness (higher is better) for a FeedForwardNetwork."""

    def solved(self, fitness: float) -> bool:
        return False
