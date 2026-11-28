"""Run the vaccination-strategy comparison pipeline (percolation + SIR) and
save the results.

Usage:
    python run_pipeline.py
    python run_pipeline.py --dataset thiers_2012 --transmissibility 0.1
    python run_pipeline.py --trials 500 --seed 42
    python run_pipeline.py --gamma 0.2          # SIR infectious period ~5 steps
    python run_pipeline.py --beta 0.01          # override SIR beta directly
"""

from __future__ import annotations

import argparse

from src.data import load_graph
from src.experiment import doses_for_coverage, percolation_sweep, sir_sweep, to_dataframe
from src.reporting import RunMetadata, save_run, timestamp_now
from src.strategies import STRATEGIES

DEFAULT_COVERAGES = [i / 20 for i in range(21)]  # 0%, 5%, ..., 100%


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="thiers_2011", choices=["thiers_2011", "thiers_2012"])
    parser.add_argument("--transmissibility", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.1, help="SIR recovery probability per step")
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="SIR infection probability per step; defaults to whatever matches "
        "--transmissibility given --gamma (T = beta / (beta + gamma))",
    )
    parser.add_argument("--max-steps", type=int, default=1000)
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
    beta = args.beta
    if beta is None:
        T = args.transmissibility
        beta = T * args.gamma / (1 - T)

    common = dict(
        dataset=args.dataset,
        trials=args.trials,
        seed=args.seed,
        n_nodes=graph.number_of_nodes(),
        n_edges=graph.number_of_edges(),
        strategies=list(STRATEGIES.keys()),
    )

    print(f"\n--- percolation: T={args.transmissibility}, trials={args.trials}, seed={args.seed} ---")
    percolation_results = percolation_sweep(
        graph, doses, transmissibility=args.transmissibility, trials=args.trials, seed=args.seed
    )
    percolation_df = to_dataframe(percolation_results)
    print(percolation_df.to_string(index=False))

    percolation_meta = RunMetadata(
        method="percolation",
        params={"transmissibility": args.transmissibility},
        timestamp=timestamp_now(),
        **common,
    )
    percolation_dir = save_run(percolation_df, percolation_meta)
    print(f"Saved percolation sweep.csv, sweep.png, and run.json to {percolation_dir}")

    print(f"\n--- SIR: beta={beta:.5f}, gamma={args.gamma}, trials={args.trials}, seed={args.seed} ---")
    sir_results = sir_sweep(
        graph,
        doses,
        beta=beta,
        gamma=args.gamma,
        trials=args.trials,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    sir_df = to_dataframe(sir_results)
    print(sir_df.to_string(index=False))

    sir_meta = RunMetadata(
        method="sir",
        params={"beta": round(beta, 5), "gamma": args.gamma, "max_steps": args.max_steps},
        timestamp=timestamp_now(),
        **common,
    )
    sir_dir = save_run(sir_df, sir_meta)
    print(f"Saved SIR sweep.csv, sweep.png, and run.json to {sir_dir}")


if __name__ == "__main__":
    main()
