"""SEC laws for the CRDT primitives: OR-Set and the weight map."""

import itertools
import random

from neat_crdt.crdt.orset import ORSet
from neat_crdt.crdt.lww import WeightMap


def _merge_all(states):
    acc = states[0].copy()
    for s in states[1:]:
        acc.merge(s)
    return acc


def test_orset_basic_add_remove():
    s = ORSet("A")
    s.add("x")
    assert "x" in s
    s.remove("x")
    assert "x" not in s


def test_orset_observed_remove_add_wins():
    # A adds x and removes it; B concurrently adds x. The concurrent add must win.
    a = ORSet("A")
    a.add("x")
    b = a.copy()                 # B has seen A's add
    b.replica_id = "B"
    a.remove("x")               # A removes the add it observed
    b.add("x")                  # B adds a *fresh* dot, unseen by A's remove
    a.merge(b.copy())
    b.merge(a.copy())
    assert "x" in a and "x" in b


def test_orset_merge_commutative_associative_idempotent():
    # three replicas with overlapping add/remove histories
    a, b, c = ORSet("A"), ORSet("B"), ORSet("C")
    for s, items in [(a, "xy"), (b, "yz"), (c, "zx")]:
        for it in items:
            s.add(it)
    a.remove("x")
    b.remove("y")

    # idempotency: merging a state with itself changes nothing
    base = _merge_all([a, b, c])
    again = base.copy().merge(base.copy())
    assert again.elements() == base.elements()

    # commutativity & associativity: any merge order -> same element set
    results = set()
    for perm in itertools.permutations([a, b, c]):
        results.add(frozenset(_merge_all([p.copy() for p in perm]).elements()))
    assert len(results) == 1


def test_orset_delta_smaller_than_full():
    a = ORSet("A")
    for i in range(50):
        a.add(i)
    b = a.copy()
    b.replica_id = "B"
    # only a couple of new ops on A since B last synced
    a.add("new1")
    a.add("new2")
    add_delta, tomb_delta = a.delta_to(b)
    transferred = sum(len(v) for v in add_delta.values()) + len(tomb_delta)
    assert transferred == 2  # delta carries only the two new dots, not all 52


def test_weightmap_converges_and_aggregates():
    # Each replica writes its own slot; merge in any order -> same effective value.
    rng = random.Random(0)
    maps = []
    for rid in ["A", "B", "C", "D"]:
        m = WeightMap()
        m.set(rid, rng.uniform(-2, 2), lamport=rng.randint(1, 5))
        maps.append(m)
    vals = set()
    for perm in itertools.permutations(maps):
        acc = perm[0].copy()
        for m in perm[1:]:
            acc.merge(m.copy())
        vals.add(round(acc.value(), 9))
    assert len(vals) == 1  # order-independent aggregate


def test_weightmap_lww_within_slot():
    m = WeightMap()
    m.set("A", 1.0, lamport=1)
    m.set("A", 9.0, lamport=5)
    m.set("A", 3.0, lamport=2)  # stale, arrives late -> ignored
    assert m.slots["A"].value == 9.0
