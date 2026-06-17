"""Pole balancing (cart-pole), self-contained physics, vectorized across episodes.

Dynamics match the classic CartPole-v1 model. Several episodes are simulated in
parallel as the batch dimension of one forward pass, so evaluating a genome over
E start states costs about the same as one episode.
"""

from __future__ import annotations

import numpy as np

from .base import Task

# physics constants (CartPole-v1)
_G = 9.8
_MC = 1.0          # cart mass
_MP = 0.1          # pole mass
_L = 0.5           # half pole length
_FORCE = 10.0
_TAU = 0.02
_TOTAL_M = _MC + _MP
_PML = _MP * _L

_X_LIM = 2.4
_THETA_LIM = 12 * np.pi / 180.0


class CartPoleTask(Task):
    name = "cartpole"
    n_inputs = 4
    n_outputs = 1
    hidden_activation = "tanh"
    output_activation = "sigmoid"

    def __init__(self, episodes: int = 6, max_steps: int = 500, seed: int = 0):
        self.episodes = episodes
        self.max_steps = max_steps
        self.max_fitness = float(max_steps)
        self._init_states = self._make_starts(seed)

    def _make_starts(self, seed: int) -> np.ndarray:
        # spread starts across position/velocity/angle so a constant action can't
        # coast; this makes the 500-step horizon a genuine control problem.
        rng = np.random.default_rng(seed)
        s = np.zeros((self.episodes, 4))
        s[:, 0] = rng.uniform(-1.0, 1.0, self.episodes)     # x
        s[:, 1] = rng.uniform(-1.0, 1.0, self.episodes)     # x_dot
        s[:, 2] = rng.uniform(-0.1, 0.1, self.episodes)     # theta (rad)
        s[:, 3] = rng.uniform(-1.0, 1.0, self.episodes)     # theta_dot
        return s.astype(float)

    @staticmethod
    def _scale(state: np.ndarray) -> np.ndarray:
        s = state.copy()
        s[:, 0] /= _X_LIM
        s[:, 1] /= 3.0
        s[:, 2] /= _THETA_LIM
        s[:, 3] /= 3.0
        return s

    def evaluate(self, net) -> float:
        state = self._init_states.copy()
        E = state.shape[0]
        alive = np.ones(E, dtype=bool)
        steps = np.zeros(E, dtype=float)

        for _ in range(self.max_steps):
            if not alive.any():
                break
            y = np.asarray(net.forward(self._scale(state))).reshape(-1)
            force = np.where(y > 0.5, _FORCE, -_FORCE)

            x, x_dot, th, th_dot = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
            costh, sinth = np.cos(th), np.sin(th)
            temp = (force + _PML * th_dot ** 2 * sinth) / _TOTAL_M
            th_acc = (_G * sinth - costh * temp) / (
                _L * (4.0 / 3.0 - _MP * costh ** 2 / _TOTAL_M)
            )
            x_acc = temp - _PML * th_acc * costh / _TOTAL_M

            x = x + _TAU * x_dot
            x_dot = x_dot + _TAU * x_acc
            th = th + _TAU * th_dot
            th_dot = th_dot + _TAU * th_acc
            state = np.stack([x, x_dot, th, th_dot], axis=1)

            ok = (np.abs(x) <= _X_LIM) & (np.abs(th) <= _THETA_LIM)
            steps += alive & ok          # count a step only while still upright
            alive = alive & ok

        return float(steps.mean())

    def solved(self, fitness: float) -> bool:
        return fitness >= 0.95 * self.max_steps
