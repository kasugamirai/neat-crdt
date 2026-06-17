"""Run every experiment and write results/summary.json + PNGs.

Note: the full suite (esp. cart-pole and 16-replica scalability) can take a few
minutes. Individual scripts can be run on their own for quicker iteration.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_alignment
import run_cartpole
import run_partition
import run_scalability
import run_xor
from _common import save_json


def main() -> None:
    summary = {}
    print("[1/5] alignment ...")
    summary["alignment"] = run_alignment.main()
    print("[2/5] xor ...")
    summary["xor"] = run_xor.main()
    print("[3/5] cartpole ...")
    summary["cartpole"] = run_cartpole.main()
    print("[4/5] partition ...")
    summary["partition"] = run_partition.main()
    print("[5/5] scalability ...")
    summary["scalability"] = run_scalability.main()
    save_json(summary, "summary.json")
    print("done.")


if __name__ == "__main__":
    main()
