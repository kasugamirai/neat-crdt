# Semantic-Identity Graph CRDTs — definitions and proof sketches

This note states the properties the prototype is designed to satisfy and sketches
why they hold. It corresponds to Stage 2 of the proposal (“design and proof of
correctness”). Proofs are sketches; the test suite checks the same statements
empirically over random histories and all merge orders.

## 1. Setup

A finite set of replicas each hold a state and may apply operations locally and
merge states received from others. Identifiers live in a set `ID` (128-bit
digests). `H` is a collision-resistant hash; we treat distinct structures as
producing distinct digests (standard cryptographic assumption).

**Naming function.** For structural elements,

```
N(input i)        = H("INPUT", i)
N(output j)       = H("OUTPUT", j)
N(bias)           = H("BIAS")
N(edge u→v)       = H("EDGE", N(u), N(v))
N(node split e)   = H("NODE", N(e))
```

`N` is well-founded: every identifier reduces, through its dependencies, to the
fixed roots `INPUT/OUTPUT/BIAS`.

**State.** A `SemanticGraphCRDT` is the tuple

```
(Vnodes, Vedges, ep, w, en, ts, log)
```

where `Vnodes, Vedges` are OR-Sets of identifiers, `ep` maps an edge id to its
endpoint ids, `w` maps an edge id to a weight map `replica → LWW(value)`, `en`
maps an edge id to an LWW boolean, `ts` maps an edge id to `(lamport, origin)`
under min-merge, and `log` is a grow-only id-keyed set of ops.

**Merge** `⊔` is component-wise: OR-Set union (with tombstones), per-key LWW for
`w` and `en`, min for `ts`, dictionary union for `ep` and `log`.

## 2. Determinism of naming

**Proposition 1.** `N` is a deterministic, replica-independent function of
structure: two replicas computing `N` for structurally identical elements obtain
equal identifiers.

*Sketch.* `N` is defined by structural recursion over endpoint/parent identifiers
and constants (indices). It reads no replica-local state (no counters, clocks, or
ids). By induction on the well-founded dependency order, equal structure yields
equal arguments to `H` at every step, hence equal digests. ∎

(Checked by `EventLog.verify_naming`: `element == recompute(kind, deps)` for every
creation op.)

## 3. Coordination-free agreement

**Proposition 2.** If two replicas independently perform semantically equivalent
structural operations (same kind, structurally equal dependencies) with no
communication, the created elements have equal identifiers.

*Sketch.* Immediate from Proposition 1: the identifier is a function of (kind,
dependency identifiers), which are equal by hypothesis. In particular both replicas
that add edge `u→v` get `N(edge u→v)`, and both that split edge `e` get
`N(node split e)` and the same two child-edge ids. ∎

**Corollary (alignment = union).** On merge, equivalent concurrent creations occupy
the *same* OR-Set element, so they coincide rather than duplicate; cross-genome
gene matching for NEAT crossover/speciation is set intersection of identifiers.
This is NEAT’s innovation number without a global counter.

## 4. Strong eventual consistency

**Proposition 3.** `⊔` is commutative, associative, and idempotent; hence replicas
that have observed the same set of operations have equal state, independent of the
order/grouping of merges (strong eventual consistency).

*Sketch.* Each component is a join-semilattice:

* OR-Set: state is (set of `(elem, dot)` adds, set of removed dots); join is
  pairwise union; an element is present iff it has a non-removed dot. Union is
  C/A/I; the derived membership is a function of the joined sets.
* `w`: a map `replica → LWW(value, lamport, replica)`. Per key, LWW takes the max
  under the total order `(lamport, replica)` — C/A/I. A map of semilattices under
  pointwise join is a semilattice.
* `en`: an LWW register — same argument.
* `ts`: min over the total order `(lamport, origin)` — C/A/I.
* `ep`, `node_meta`, `log`: id-keyed dictionaries whose entries are immutable and
  uniquely determined by the key; union is C/A/I. These are monotonic
  *provenance/lookup caches* (the log additionally powers `verify_naming`); the
  active view is reconstructed only from the OR-Sets and `w`/`en`/`ts`, never from
  `log`. They converge, but the meaningful (active) state does not depend on them.

A finite product of semilattices is a semilattice under component-wise join, so
`⊔` is C/A/I. ∎

## 5. Referential integrity

**Proposition 4.** In the active view, every active edge has both endpoints
present; i.e. the view never references a missing node.

*Sketch.* `active_edges()` filters candidates to those whose endpoints are both in
`Vnodes` *before* acceptance; acceptance only removes edges (cycle skips), never
adds. Hence the predicate holds for every returned edge. ∎

(Checked by `referential_violations() == 0`.)

## 6. Acyclicity and merge-order independence

**Proposition 5.** The active view is acyclic, and is identical on all replicas
that have merged the same operations (independent of merge order).

*Sketch.* Candidates are sorted by the total order `key(e) = (ts[e], e)`. The
greedy pass accepts `e = u→v` iff `v` cannot already reach `u` through previously
accepted edges; therefore no accepted edge closes a cycle, and the accepted set is
acyclic (it is built as a DAG by construction). Determinism: `ts` is min-merged and
`e` is a content hash, so `key` is a function of the converged state (Prop. 3) and
identical across replicas; the greedy procedure is deterministic given the order.
Hence all replicas accept the same set. This is the highly-available move operation
of Kleppmann et al. (global order + skip cycle-creating ops, with out-of-order
arrivals handled by undo-do-redo) specialized to edge insertion. Note we obtain
the same *result* by deterministically recomputing the active view from converged
state on each read; we do not implement the incremental undo-do-redo algorithm
itself (an optimization, not a correctness requirement). ∎

(Checked by `has_cycle() == False` and equal `state_signature()` across merge
orders.)

## 7. Weights preserve SEC

**Lemma.** The effective weight `value()` is a deterministic function of the
converged weight map; therefore it converges and does not break SEC, even though
numeric averaging of *operations* is not a CRDT.

*Sketch.* The map `replica → LWW(value)` is a CvRDT (§4). `value()` reads it and
returns `mean` of the per-replica values — a pure function of the converged map.
Equal converged maps give equal effective weights. We never merge by averaging
operations; we average the converged contributions at read time. ∎

## 8. What is *not* claimed

* `H`-collisions are assumed away (cryptographic hash). Under collisions, identity
  could conflate distinct structures — the standard content-addressing caveat.
* These are proof sketches, not machine-checked proofs.
* The active-view recomputation is `O(E · (V+E))` in the worst case (a cycle check
  per candidate); fine for NEAT-scale graphs, not optimized for very large graphs.
