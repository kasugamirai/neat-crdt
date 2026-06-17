"""Semantic-identity naming: determinism, recursion, coordination-free collision."""

from neat_crdt.hashing import h_edge, h_input, h_node, h_output
from neat_crdt.naming import EventLog, Op, OpKind


def test_fixed_roots_are_deterministic():
    assert h_input(0) == h_input(0)
    assert h_input(0) != h_input(1)
    assert h_output(0) != h_input(0)


def test_same_connection_same_identity_no_coordination():
    # Two replicas, zero communication, independently "add edge in0 -> out0".
    in0, out0 = h_input(0), h_output(0)
    e_replica_a = h_edge(in0, out0)
    e_replica_b = h_edge(in0, out0)
    assert e_replica_a == e_replica_b  # coordination-free innovation number


def test_split_naming_is_recursive_and_agrees():
    in0, out0 = h_input(0), h_output(0)
    e = h_edge(in0, out0)
    # both replicas split the same edge -> same new node, same child edges
    n_a = h_node(e)
    n_b = h_node(e)
    assert n_a == n_b
    assert h_edge(in0, n_a) == h_edge(in0, n_b)
    assert h_edge(n_a, out0) == h_edge(n_b, out0)
    # a different parent edge yields a different node
    e2 = h_edge(h_input(1), out0)
    assert h_node(e2) != n_a


def _build_log(origin: str) -> EventLog:
    log = EventLog()
    in0, in1, out0 = h_input(0), h_input(1), h_output(0)
    log.record(Op(OpKind.SEED_INPUT, in0, data=(0,), origin=origin))
    log.record(Op(OpKind.SEED_INPUT, in1, data=(1,), origin=origin))
    log.record(Op(OpKind.SEED_OUTPUT, out0, data=(0,), origin=origin))
    e0 = h_edge(in0, out0)
    log.record(Op(OpKind.ADD_EDGE, e0, deps=(in0, out0), origin=origin))
    n = h_node(e0)
    log.record(Op(OpKind.SPLIT_EDGE, n, deps=(e0,), origin=origin))
    log.record(Op(OpKind.ADD_EDGE, h_edge(in0, n), deps=(in0, n), origin=origin))
    log.record(Op(OpKind.ADD_EDGE, h_edge(n, out0), deps=(n, out0), origin=origin))
    return log


def test_verify_naming_holds():
    assert _build_log("A").verify_naming()


def test_independent_logs_merge_to_same_size():
    # Same structural history on two replicas with different origins -> identical
    # op ids -> the merged log is no bigger than either (creation ops dedup).
    a, b = _build_log("A"), _build_log("B")
    na, nb = len(a), len(b)
    a.merge(b)
    assert len(a) == na == nb  # full collapse: coordination-free agreement
    assert a.verify_naming()


def test_ancestors_and_depth():
    log = _build_log("A")
    in0, out0 = h_input(0), h_output(0)
    e0 = h_edge(in0, out0)
    n = h_node(e0)
    # the inserted node depends (transitively) on the original endpoints
    anc = log.ancestors(n)
    assert in0 in anc and out0 in anc
    assert log.depth(in0) == 0
    assert log.depth(n) == log.depth(e0) + 1
