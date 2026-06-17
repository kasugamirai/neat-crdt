"""Phenotype construction + forward pass (numpy backend)."""

import numpy as np

from neat_crdt.graph_crdt import SemanticGraphCRDT
from neat_crdt.hashing import h_bias, h_input, h_output
from neat_crdt.nn.network import network_from_crdt


def _xor_inputs():
    return np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)


def test_forward_shapes_and_determinism():
    g = SemanticGraphCRDT("A")
    g.seed(2, 1)
    i0, i1, o0, b = h_input(0), h_input(1), h_output(0), h_bias()
    g.add_edge(i0, o0, 1.0)
    g.add_edge(i1, o0, 1.0)
    g.add_edge(b, o0, -0.5)
    net = network_from_crdt(g)
    y = np.asarray(net.forward(_xor_inputs()))
    assert y.shape == (4, 1)
    # deterministic
    y2 = np.asarray(net.forward(_xor_inputs()))
    assert np.allclose(y, y2)


def test_linear_response_monotonic():
    # output = sigmoid(w*(x0+x1) - 0.5); increasing inputs -> increasing output
    g = SemanticGraphCRDT("A")
    g.seed(2, 1)
    i0, i1, o0, b = h_input(0), h_input(1), h_output(0), h_bias()
    g.add_edge(i0, o0, 4.0)
    g.add_edge(i1, o0, 4.0)
    g.add_edge(b, o0, -2.0)
    net = network_from_crdt(g)
    y = np.asarray(net.forward(_xor_inputs()))[:, 0]
    assert y[0] < y[1] <= y[3] and y[0] < y[2] <= y[3]


def test_hidden_node_forward_runs():
    g = SemanticGraphCRDT("A")
    g.seed(2, 1)
    i0, o0 = h_input(0), h_output(0)
    e = g.add_edge(i0, o0, 1.0)
    g.split_edge(e)  # insert a hidden node
    net = network_from_crdt(g)
    assert net.n_hidden == 1
    y = np.asarray(net.forward(_xor_inputs()))
    assert y.shape == (4, 1) and np.all(np.isfinite(y))
