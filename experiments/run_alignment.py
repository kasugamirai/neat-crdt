"""Coordination-free alignment: semantic identity vs naive local ids.

Shows (a) equivalent concurrent innovations stay a single element under semantic
naming while the naive baseline duplicates them once per replica, and (b) the
collaborative-editing driving case converges after partition+heal with zero
invariant violations.
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _common import C_NAIVE, C_SEM, save_fig, save_json, style  # noqa: E402
from neat_crdt.tasks.graph_edit import alignment_scaling, run_collaborative_editing  # noqa: E402


def main() -> dict:
    style()
    import matplotlib.pyplot as plt

    # (a) alignment scaling
    Rs = [1, 2, 4, 8, 16, 32]
    sem, nai = alignment_scaling(Rs, n_shared=5, n_in=4, n_out=2)

    # (b) collaborative editing across replica counts (with partition + heal)
    collab = {}
    for R in [2, 4, 6, 8]:
        r = run_collaborative_editing(n_replicas=R, n_private=3, seed=1)
        collab[R] = {
            "converged_after_heal": r.converged_after_heal,
            "diverged_during_partition": r.diverged_during_partition,
            "semantic_hidden": r.total_hidden,
            "naive_hidden": r.naive_total_hidden,
            "duplication_factor": round(r.duplication_factor, 3),
            "ref_violations": r.ref_violations,
            "cycles": r.cycles,
            "comm_units": r.comm_units,
        }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(Rs, sem, "o-", color=C_SEM, label="semantic identity (proposed)")
    ax1.plot(Rs, nai, "s--", color=C_NAIVE, label="naive local id (baseline)")
    ax1.set_xlabel("number of replicas")
    ax1.set_ylabel("distinct nodes after merge")
    ax1.set_title("Equivalent concurrent innovations\n(5 shared splits, no coordination)")
    ax1.legend()

    R_keys = list(collab.keys())
    dup = [collab[R]["duplication_factor"] for R in R_keys]
    ax2.bar([str(r) for r in R_keys], dup, color=C_SEM)
    ax2.axhline(1.0, color=C_NAIVE, ls="--", lw=1, label="ideal (=1.0, no duplication)")
    ax2.set_xlabel("number of replicas")
    ax2.set_ylabel("naive / semantic node count")
    ax2.set_title("Collaborative editing: structural duplication\n"
                  "(semantic converges, 0 integrity/cycle violations)")
    ax2.legend()
    save_fig(fig, "alignment.png")

    summary = {
        "alignment_scaling": {"replicas": Rs, "semantic": sem, "naive": nai},
        "collaborative_editing": collab,
    }
    save_json(summary, "alignment.json")
    return summary


if __name__ == "__main__":
    s = main()
    print("alignment scaling semantic:", s["alignment_scaling"]["semantic"])
    print("alignment scaling naive   :", s["alignment_scaling"]["naive"])
