"""Semantic-Identity Graph CRDTs.

Coordination-free naming of semantically equivalent concurrent structural
mutations, with decentralized neuroevolution (NEAT) as a driving case.

Public surface is intentionally small; import submodules directly for detail.
"""

__version__ = "0.1.0"

# Convenience re-exports. Guarded so a partially-built tree still imports
# (submodules can always be imported directly, e.g. `from neat_crdt.crdt ...`).
try:  # pragma: no cover - import plumbing
    from .hashing import EID, h_input, h_output, h_edge, h_node, h_op  # noqa: F401
    from .naming import EventLog, Op, OpKind  # noqa: F401
    from .graph_crdt import SemanticGraphCRDT, NodeKind  # noqa: F401
except Exception:  # noqa: BLE001
    pass
