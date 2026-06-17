"""Content-addressed, recursive naming primitives.

This module is the heart of the proposal: an element's *semantic identity* is a
Merkle-style content-addressed hash derived from its creation history (the event
causal graph). Because identity is computed purely from structure, two replicas
that independently perform the *same* structural mutation derive the *same*
identifier with no communication.

Naming scheme
-------------
    ID(input  i)            = H("INPUT",  i)
    ID(output j)            = H("OUTPUT", j)
    ID(bias)                = H("BIAS")
    ID(edge u -> v)         = H("EDGE", ID(u), ID(v))
    ID(node from split e)   = H("NODE", ID(e))

Input/output/bias nodes are the fixed roots. Every other identifier bottoms out,
recursively, at those roots -- exactly a Merkle hash over the causal history.

Key properties (verified in tests):
  * Determinism: same structure  -> same EID on every replica.
  * Collision-freedom (cryptographic): different structure -> different EID whp.
  * No coordination: no global counter, registry, or message exchange is needed.

This directly makes NEAT's *innovation number* coordination-free: the "innovation"
of adding edge (u, v) is simply ID(edge u->v); splitting edge e to insert a node
is ID(node from split e). Equivalent concurrent innovations collide *by design*.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Iterable

# 128-bit digests: compact, ample collision resistance for our scale.
DIGEST_SIZE = 16


@dataclass(frozen=True, order=True)
class EID:
    """An element identifier: an opaque, content-addressed digest.

    Frozen + ordered so it is hashable, usable as a dict/set key, and sortable
    (canonical ordering matters for deterministic, order-independent merges).
    """

    raw: bytes

    def hex(self) -> str:
        return self.raw.hex()

    @property
    def short(self) -> str:
        """Short prefix for human-readable logs/plots."""
        return self.raw.hex()[:8]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"EID({self.short})"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.short

    @classmethod
    def from_hex(cls, s: str) -> "EID":
        return cls(bytes.fromhex(s))


# --------------------------------------------------------------------------- #
# Canonical, unambiguous encoding (length-prefixed, type-tagged).
# --------------------------------------------------------------------------- #
def _field(tag: bytes, payload: bytes) -> bytes:
    """A single self-delimiting field: 1-byte tag + 4-byte length + payload."""
    return tag + len(payload).to_bytes(4, "big") + payload


def _encode_part(p: object) -> bytes:
    if isinstance(p, EID):
        return _field(b"#", p.raw)
    if isinstance(p, bool):  # before int! bool is a subclass of int
        return _field(b"b", b"\x01" if p else b"\x00")
    if isinstance(p, int):
        n = abs(p)
        body = n.to_bytes((n.bit_length() + 7) // 8 or 1, "big")
        return _field(b"-" if p < 0 else b"+", body)
    if isinstance(p, float):
        # canonical IEEE-754; normalize -0.0 to 0.0 for stable identity
        return _field(b"f", struct.pack(">d", p + 0.0))
    if isinstance(p, str):
        return _field(b"s", p.encode("utf-8"))
    if isinstance(p, bytes):
        return _field(b"y", p)
    if p is None:
        return _field(b"0", b"")
    if isinstance(p, (tuple, list)):
        inner = b"".join(_encode_part(x) for x in p)
        return _field(b"L", inner)
    raise TypeError(f"cannot canonically encode {type(p)!r}")


def digest(tag: bytes, parts: Iterable[object]) -> EID:
    """Compute an EID = blake2b(tag, canonical-encoding(parts))."""
    h = hashlib.blake2b(digest_size=DIGEST_SIZE)
    h.update(_field(b"T", tag))
    for p in parts:
        h.update(_encode_part(p))
    return EID(h.digest())


# --------------------------------------------------------------------------- #
# The naming scheme.
# --------------------------------------------------------------------------- #
def h_input(i: int) -> EID:
    """Identity of fixed input node i."""
    return digest(b"INPUT", [int(i)])


def h_output(j: int) -> EID:
    """Identity of fixed output node j."""
    return digest(b"OUTPUT", [int(j)])


def h_bias() -> EID:
    """Identity of the (single) bias node."""
    return digest(b"BIAS", [])


def h_edge(src: EID, dst: EID) -> EID:
    """Identity of a directed edge src -> dst.

    Content-addressed by endpoints: the SAME connection proposed on different
    replicas yields the SAME identity. This is NEAT's innovation number for
    'add connection', made coordination-free.
    """
    return digest(b"EDGE", [src, dst])


def h_node(split_edge: EID) -> EID:
    """Identity of a node created by splitting `split_edge`.

    Recursive naming over creation history: the node's identity is a function of
    the edge it split, which is a function of that edge's endpoints, and so on
    down to the fixed roots. Two replicas splitting the same edge agree.
    """
    return digest(b"NODE", [split_edge])


def h_op(kind: str, deps: Iterable[EID], salt: object = None) -> EID:
    """Content address of a *generic* operation in the event log.

    Used for provenance / the causal-graph view. `salt` lets callers force
    distinct identities for genuinely distinct (non-semantic) events; leave it
    None for semantic, coordination-free identity.
    """
    return digest(b"OP", [str(kind), tuple(deps), salt])
