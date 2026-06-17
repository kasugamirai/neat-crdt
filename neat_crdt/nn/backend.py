"""Pluggable array backend: NumPy (default, verified) or MLX (Apple Silicon).

NEAT phenotypes are tiny and irregular, so the *verified* path is NumPy -- it is
fastest for small networks and runs anywhere (incl. the Linux CI used to develop
this). MLX is offered as an opt-in backend that runs the same forward pass on
the Apple-Silicon GPU/ANE; select it with ``get_backend("mlx")`` on a Mac.

Both backends expose the same minimal surface, so :mod:`neat_crdt.nn.network` is
backend-agnostic. We deliberately keep ops to elementwise math over per-node
activation vectors of shape ``[batch]`` -- which is exactly the shape that lets a
single genome's forward pass vectorize across the input batch.
"""

from __future__ import annotations


class NumpyBackend:
    name = "numpy"

    def __init__(self) -> None:
        import numpy as np

        self.np = np
        self.float = np.float32

    def asarray(self, x):
        return self.np.asarray(x, dtype=self.float)

    def zeros(self, n):
        return self.np.zeros(n, dtype=self.float)

    def ones(self, n):
        return self.np.ones(n, dtype=self.float)

    def stack_cols(self, cols):
        return self.np.stack(cols, axis=1)

    def to_numpy(self, x):
        return self.np.asarray(x)

    # activations
    def tanh(self, x):
        return self.np.tanh(x)

    def sigmoid(self, x):
        return 1.0 / (1.0 + self.np.exp(-self.np.clip(x, -30.0, 30.0)))

    def relu(self, x):
        return self.np.maximum(x, 0.0)

    def identity(self, x):
        return x


class MLXBackend:
    name = "mlx"

    def __init__(self) -> None:
        try:
            import mlx.core as mx
        except Exception as exc:  # pragma: no cover - only on non-mac
            raise RuntimeError(
                "MLX backend requested but `mlx` is not importable. Install on "
                "macOS arm64 with `pip install mlx`. Use get_backend('numpy') "
                "elsewhere."
            ) from exc
        self.mx = mx
        self.float = mx.float32

    def asarray(self, x):
        return self.mx.array(x, dtype=self.float)

    def zeros(self, n):
        return self.mx.zeros((n,), dtype=self.float)

    def ones(self, n):
        return self.mx.ones((n,), dtype=self.float)

    def stack_cols(self, cols):
        return self.mx.stack(cols, axis=1)

    def to_numpy(self, x):
        import numpy as np

        self.mx.eval(x)
        return np.array(x)

    def tanh(self, x):
        return self.mx.tanh(x)

    def sigmoid(self, x):
        return self.mx.sigmoid(x)

    def relu(self, x):
        return self.mx.maximum(x, 0.0)

    def identity(self, x):
        return x


_CACHE: dict = {}


def get_backend(name: str = "numpy"):
    """Return a (cached) backend by name: 'numpy' or 'mlx'."""
    name = (name or "numpy").lower()
    if name not in _CACHE:
        if name == "numpy":
            _CACHE[name] = NumpyBackend()
        elif name == "mlx":
            _CACHE[name] = MLXBackend()
        else:
            raise ValueError(f"unknown backend {name!r} (use 'numpy' or 'mlx')")
    return _CACHE[name]


def activation_fn(backend, name: str):
    return {
        "tanh": backend.tanh,
        "sigmoid": backend.sigmoid,
        "relu": backend.relu,
        "identity": backend.identity,
    }[name]
