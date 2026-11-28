"""Run the vaccination-strategy comparison pipeline and print the results.

Usage:
    python run_pipeline.py
    python run_pipeline.py --dataset thiers_2012 --transmissibility 0.1
    python run_pipeline.py --trials 500 --seed 42
"""

from __future__ import annotations

import argparse

from src.data import load_graph
from src.experiment import doses_for_coverage, percolation_sweep, to_dataframe
from src.reporting import RunMetadata, save_run, timestamp_now
from src.strategies import STRATEGIES

DEFAULT_COVERAGES = [i / 20 for i in range(21)]  # 0%, 5%, ..., 100%


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="thiers_2011", choices=["thiers_2011", "thiers_2012"])
    parser.add_argument("--transmissibility", type=float, default=0.05)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    graph = load_graph(args.dataset)
    print(f"Loaded {args.dataset}: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    print(f"Registered strategies: {list(STRATEGIES.keys())}")
    if not STRATEGIES:
        print("No strategies registered -- add one under src/strategies/ first.")
        return

    doses = doses_for_coverage(graph, DEFAULT_COVERAGES)
    print(f"Transmissibility T={args.transmissibility}, trials={args.trials}, seed={args.seed}")
    print()

    results = percolation_sweep(
        graph, doses, transmissibility=args.transmissibility, trials=args.trials, seed=args.seed
    )
    df = to_dataframe(results)
    print(df.to_string(index=False))

    meta = RunMetadata(
        dataset=args.dataset,
        transmissibility=args.transmissibility,
        trials=args.trials,
        seed=args.seed,
        n_nodes=graph.number_of_nodes(),
        n_edges=graph.number_of_edges(),
        strategies=list(STRATEGIES.keys()),
        timestamp=timestamp_now(),
    )
    run_dir = save_run(df, meta)
    print()
    print(f"Saved sweep.csv, sweep.png, and run.json to {run_dir}")


if __name__ == "__main__":
    main()
