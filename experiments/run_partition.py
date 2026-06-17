"""Partition tolerance.

Left  : a shared graph edited concurrently by 8 replicas; the number of distinct
        replica states drops to the #partitions while split, then to 1 after heal
        (strong eventual consistency under partition + reconnect).
Right : decentralized XOR still converges when the island network is partitioned
        for part of the run.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _common import C_ACCENT, C_DECENTRAL, save_fig, save_json, style  # noqa: E402
from neat_crdt.decentral.decentral_neat import run_decentralized_neat, split_then_heal  # noqa: E402
from neat_crdt.decentral.network_sim import NetworkSim  # noqa: E402
from neat_crdt.eval.metrics import mean_std_curve  # noqa: E402
from neat_crdt.neat.config import NEATConfig  # noqa: E402
from neat_crdt.tasks.graph_edit import (  # noqa: E402
    _apply_private_semantic, _apply_shared_semantic, _semantic_replica)
import random  # noqa: E402


def _consistency_timeline(K=8, rounds=14, heal_at=8):
    """Replicas diverge (concurrent edits), partitioned from the start; the two
    groups converge internally to 2 distinct states, then heal to a single one."""
    groups = [list(range(0, K // 2)), list(range(K // 2, K))]
    reps = [_semantic_replica(i, 3, 2) for i in range(K)]
    for i, r in enumerate(reps):
        _apply_shared_semantic(r, [(0, 0), (1, 0), (2, 1)])
        _apply_private_semantic(r, 3, random.Random(i))
    net = NetworkSim(K, random.Random(0), topology="complete")
    net.partition(groups)  # partitioned from round 0
    distinct = []
    for t in range(rounds):
        if t == heal_at:
            net.heal()
        distinct.append(len(set(r.state_signature() for r in reps)))  # measure first
        for i, r in enumerate(reps):
            for j in net.neighbors(i):
                r.merge(reps[j])
    return distinct, 0, heal_at


def _xor_under_partition(seeds=(0, 1), gens=70):
    part_curves, free_curves = [], []
    for s in seeds:
        cfg = NEATConfig(pop_size=160, max_generations=gens, seed=s)
        sched = split_then_heal(20, 45, [[0, 1], [2, 3]])
        net = NetworkSim(4, random.Random(s), topology="ring")
        rp = run_decentralized_neat(XORTask(), cfg, n_replicas=4, sync_interval=5,
                                    migration_k=2, network=net, schedule=sched)
        part_curves.append([h["global_best"] for h in rp.history])
        rf = run_decentralized_neat(XORTask(), cfg, n_replicas=4, sync_interval=5,
                                    migration_k=2)
        free_curves.append([h["global_best"] for h in rf.history])
    return part_curves, free_curves


from neat_crdt.tasks.xor import XORTask  # noqa: E402


def main() -> dict:
    style()
    import numpy as np
    import matplotlib.pyplot as plt

    distinct, split_at, heal_at = _consistency_timeline()
    part_curves, free_curves = _xor_under_partition()
    pm, ps = mean_std_curve(part_curves)
    fm, fs = mean_std_curve(free_curves)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax1.axvspan(split_at, heal_at, color=C_ACCENT, alpha=0.12, label="partitioned")
    ax1.plot(range(len(distinct)), distinct, "o-", color=C_DECENTRAL)
    ax1.set_xlabel("anti-entropy round")
    ax1.set_ylabel("# distinct replica states (8 replicas)")
    ax1.set_title("Shared-graph editing:\nconverges to 1 after reconnect")
    ax1.set_yticks(range(0, max(distinct) + 1))
    ax1.legend()

    xp = np.arange(len(pm))
    ax2.axvspan(20, 45, color=C_ACCENT, alpha=0.12, label="network partitioned")
    ax2.plot(xp, fm, color="#9ca3af", label="no partition")
    ax2.plot(xp, pm, color=C_DECENTRAL, label="with partition")
    ax2.fill_between(xp, pm - ps, pm + ps, color=C_DECENTRAL, alpha=0.15)
    ax2.axhline(3.9, color="#9ca3af", ls=":", lw=1)
    ax2.set_xlabel("generation")
    ax2.set_ylabel("global best fitness (XOR)")
    ax2.set_title("Decentralized NEAT:\npartition-tolerant convergence")
    ax2.legend(loc="lower right")
    save_fig(fig, "partition.png")

    summary = {
        "consistency_timeline": distinct,
        "converged_to_one_after_heal": distinct[-1] == 1,
        "peak_divergence": max(distinct),
        "stable_groups_during_partition": distinct[heal_at - 1],
        "xor_partition_final": float(pm[-1]),
        "xor_free_final": float(fm[-1]),
    }
    save_json(summary, "partition.json")
    return summary


if __name__ == "__main__":
    print(main())
