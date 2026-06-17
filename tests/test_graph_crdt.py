"""Semantic Graph CRDT: SEC, coordination-free alignment, integrity, acyclicity."""

from neat_crdt.graph_crdt import SemanticGraphCRDT
from neat_crdt.hashing import h_edge, h_input, h_output


def _seed(rid, ni=3, no=1):
    g = SemanticGraphCRDT(rid)
    g.seed(ni, no)
    return g


def test_coordination_free_edge_alignment():
    # Two replicas, no communication, both add the SAME connection i0 -> out0.
    a, b = _seed("A"), _seed("B")
    i0, o0 = h_input(0), h_output(0)
    ea = a.add_edge(i0, o0, 0.5)
    eb = b.add_edge(i0, o0, -0.5)
    assert ea == eb  # identical semantic identity, computed independently
    a.merge(b)
    # exactly one edge exists after merge -- they aligned by construction
    assert len(a.edges) == 1
    # weight is the deterministic aggregate of the two contributions: mean(0.5,-0.5)=0
    (_eid, _s, _d, w) = a.active_edges()[0]
    assert abs(w - 0.0) < 1e-9


def test_coordination_free_split_alignment():
    # Both replicas split the same edge -> same new node and child edges.
    a, b = _seed("A", 1, 1), _seed("B", 1, 1)
    i0, o0 = h_input(0), h_output(0)
    e = a.add_edge(i0, o0, 1.0)
    b.add_edge(i0, o0, 1.0)
    na, _, _ = a.split_edge(e)
    nb, _, _ = b.split_edge(e)
    assert na == nb
    a.merge(b)
    # one hidden node, two active child edges (parent disabled) -> no duplication
    ph = a.to_phenotype()
    assert len(ph.hidden) == 1
    assert len(ph.connections) == 2


def test_strong_eventual_consistency_merge_order_independent():
    a, b = _seed("A"), _seed("B")
    i0, i1, o0 = h_input(0), h_input(1), h_output(0)
    # overlapping + divergent edits
    a.add_edge(i0, o0, 0.3)
    a.add_edge(i1, o0, 0.7)
    b.add_edge(i0, o0, 0.9)      # equivalent edge, different weight
    b.add_edge(i1, h_input(2), 0.1)

    ab = a.copy().merge(b.copy())
    ba = b.copy().merge(a.copy())
    assert ab.state_signature() == ba.state_signature()

    # idempotency: re-merging the same peer changes nothing
    twice = a.copy().merge(b.copy()).merge(b.copy())
    assert twice.state_signature() == ab.state_signature()


def test_referential_integrity_dangling_edge_inactive():
    # An edge whose endpoint node is absent must not appear in the active view.
    a = SemanticGraphCRDT("A")
    a.seed(1, 1)
    i0, o0 = h_input(0), h_output(0)
    ghost = h_input(99)  # never seeded / present
    a.add_edge(i0, o0, 1.0)
    a.add_edge(i0, ghost, 1.0)        # dangling: ghost not present
    a.add_edge(ghost, o0, 1.0)        # dangling
    conns = a.active_edges()
    assert len(conns) == 1            # only i0 -> o0 survives
    assert a.referential_violations() == 0


def test_acyclicity_resolved_deterministically():
    # Concurrent edges that individually are fine but jointly form a cycle.
    a, b = _seed("A"), _seed("B")
    i0, i1, i2 = h_input(0), h_input(1), h_input(2)
    a.add_edge(i0, i1, 1.0)
    a.add_edge(i1, i2, 1.0)
    b.add_edge(i2, i0, 1.0)           # closes i0->i1->i2->i0 after merge

    ab = a.copy().merge(b.copy())
    ba = b.copy().merge(a.copy())
    # active view is acyclic on both, and at least one edge was skipped
    assert not ab.has_cycle()
    assert not ba.has_cycle()
    assert ab.cycle_skips >= 1
    # deterministic: same active view regardless of merge order
    assert ab.state_signature() == ba.state_signature()
    # the skipped edge still exists in the CRDT membership (not lost)
    assert len(ab.edges) == 3


def test_three_way_associativity():
    a, b, c = _seed("A"), _seed("B"), _seed("C")
    i0, i1, i2, o0 = h_input(0), h_input(1), h_input(2), h_output(0)
    a.add_edge(i0, o0, 0.1)
    b.add_edge(i1, o0, 0.2)
    c.add_edge(i2, o0, 0.3)
    left = a.copy().merge(b.copy()).merge(c.copy())
    right = a.copy().merge(b.copy().merge(c.copy()))
    assert left.state_signature() == right.state_signature()
