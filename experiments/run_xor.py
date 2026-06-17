"""XOR: centralized baseline vs decentralized (island) NEAT convergence."""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _common import C_CENTRAL, C_DECENTRAL, save_fig, save_json, style  # noqa: E402
from neat_crdt.decentral.decentral_neat import run_decentralized_neat  # noqa: E402
from neat_crdt.eval.metrics import first_crossing, mean_std_curve  # noqa: E402
from neat_crdt.neat.config import NEATConfig  # noqa: E402
from neat_crdt.neat.neat import run_neat  # noqa: E402
from neat_crdt.tasks.xor import XORTask  # noqa: E402

SEEDS = [0, 1, 2]
GENS = 80


def main() -> dict:
    style()
    import numpy as np
    import matplotlib.pyplot as plt

    cen_curves, dec_curves = [], []
    cen_solve, dec_solve = [], []
    for s in SEEDS:
        cfg = NEATConfig(pop_size=150, max_generations=GENS, seed=s)
        rc = run_neat(XORTask(), cfg, rng=random.Random(s))
        cen_curves.append([h["best_fitness"] for h in rc.history])
        cen_solve.append(rc.solved_generation)

        cfg2 = NEATConfig(pop_size=160, max_generations=GENS, seed=s)
        rd = run_decentralized_neat(XORTask(), cfg2, n_replicas=4,
                                    sync_interval=5, migration_k=2)
        dec_curves.append([h["global_best"] for h in rd.history])
        dec_solve.append(rd.solved_generation)

    cm, cs = mean_std_curve(cen_curves)
    dm, ds = mean_std_curve(dec_curves)
    x = np.arange(len(cm))

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(x, cm, color=C_CENTRAL, label="centralized NEAT")
    ax.fill_between(x, cm - cs, cm + cs, color=C_CENTRAL, alpha=0.15)
    ax.plot(np.arange(len(dm)), dm, color=C_DECENTRAL, label="decentralized (4 islands)")
    ax.fill_between(np.arange(len(dm)), dm - ds, dm + ds, color=C_DECENTRAL, alpha=0.15)
    ax.axhline(3.9, color="#9ca3af", ls=":", lw=1, label="solved (3.9 / 4.0)")
    ax.set_xlabel("generation")
    ax.set_ylabel("best fitness (4 - SSE)")
    ax.set_title("XOR convergence: decentralized matches centralized")
    ax.legend(loc="lower right")
    save_fig(fig, "xor.png")

    summary = {
        "seeds": SEEDS,
        "centralized_final": float(cm[-1]), "decentralized_final": float(dm[-1]),
        "centralized_solve_gens": cen_solve, "decentralized_solve_gens": dec_solve,
    }
    save_json(summary, "xor.json")
    return summary


if __name__ == "__main__":
    print(main())
