"""Describe a contact network as a whole: summary stats, a network drawing,
and a degree distribution -- saved under results/, separate from the
strategy-comparison sweeps in run_pipeline.py.

Usage:
    python describe_network.py
    python describe_network.py --dataset thiers_2012
"""

from __future__ import annotations

import argparse

from src.data import load_graph
from src.network_report import save_network_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="thiers_2011", choices=["thiers_2011", "thiers_2012"])
    args = parser.parse_args()

    graph = load_graph(args.dataset)
    run_dir = save_network_report(graph, args.dataset)

    print((run_dir / "summary.json").read_text())
    print()
    print(f"Saved network.png, degree_distribution.png, and summary.json to {run_dir}")


if __name__ == "__main__":
    main()
