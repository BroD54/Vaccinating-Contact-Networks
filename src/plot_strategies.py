"""Compare vaccination strategies under percolation and SIR.

Runs the team's sweeps (src/experiment.py) and saves, per dataset:
  results/strategy_sweep_<dataset>.csv   mean % infected and chance of a big outbreak
  results/strategy_sweep_<dataset>.png   2x2 plot: model (columns) x measure (rows)

Usage:
    python -m src.plot_strategies
    python -m src.plot_strategies --dataset thiers_2011 --trials 500
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import load_graph
from src.experiment import doses_for_coverage, percolation_sweep, sir_sweep
from src.reporting import RESULTS_DIR
from src.strategies import STRATEGIES

COVERAGES = [i / 20 for i in range(21)]  # 0%, 5%, ..., 100%
BIG = 0.10  # an outbreak reaching 10% of people counts as "big"
COLORS = {"random": "gray", "contact_matrix": "#2a78d6", "acquaintance": "#eb6834",
          "degree": "#1baf7a", "betweenness": "#eda100"}


def cache_deterministic(strategies: dict) -> dict:
    """Degree and betweenness pick the same people every trial, so compute them once."""
    cached = dict(strategies)
    for name in ("degree", "betweenness"):
        if name in strategies:
            memo: dict = {}

            def select(graph, n_doses, rng=None, pick=strategies[name], memo=memo):
                if n_doses not in memo:
                    memo[n_doses] = set(pick(graph, n_doses, rng))
                return set(memo[n_doses])

            cached[name] = select
    return cached


def summarize(results, method: str, n: int) -> list[dict]:
    """Turn each strategy's list of outbreak sizes into the two measures."""
    rows = []
    for r in results:
        frac = np.array(r.outbreak_sizes) / n
        rows.append({
            "method": method,
            "strategy": r.strategy,
            "coverage": r.coverage,
            "mean_infected": frac.mean(),
            "ci95": 1.96 * frac.std(ddof=1) / np.sqrt(len(frac)),
            "chance_big": (frac >= BIG).mean(),
        })
    return rows


def plot(df: pd.DataFrame, dataset: str, path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for col, method in enumerate(["percolation", "sir"]):
        for row, metric in enumerate(["mean_infected", "chance_big"]):
            ax = axes[row, col]
            for name, g in df[df.method == method].groupby("strategy"):
                x, y = g.coverage * 100, g[metric] * 100
                ax.plot(x, y, marker="o", markersize=3, color=COLORS.get(name), label=name)
                if metric == "mean_infected":  # shaded band = 95% confidence interval
                    band = g.ci95 * 100
                    ax.fill_between(x, y - band, y + band, color=COLORS.get(name), alpha=0.15)
            ax.set_xlim(0, 80)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3)
    axes[0, 0].set_title("Percolation")
    axes[0, 1].set_title("SIR")
    axes[0, 0].set_ylabel("Mean % infected")
    axes[1, 0].set_ylabel(f"Chance of an outbreak ≥ {BIG:.0%} (%)")
    for ax in axes[1]:
        ax.set_xlabel("Vaccination coverage (%)")
    axes[0, 0].legend()
    fig.suptitle(f"Vaccination strategies compared: {dataset}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="both", choices=["thiers_2011", "thiers_2012", "both"])
    parser.add_argument("--transmissibility", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    T, gamma = args.transmissibility, args.gamma
    beta = T * gamma / (1 - T)  # same conversion as run_pipeline.py
    datasets = ["thiers_2011", "thiers_2012"] if args.dataset == "both" else [args.dataset]

    for dataset in datasets:
        graph = load_graph(dataset)
        doses = doses_for_coverage(graph, COVERAGES)
        strategies = cache_deterministic(STRATEGIES)
        n = graph.number_of_nodes()

        perc = percolation_sweep(graph, doses, T, strategies, args.trials, args.seed)
        sir = sir_sweep(graph, doses, beta, gamma, strategies, args.trials, seed=args.seed)
        df = pd.DataFrame(summarize(perc, "percolation", n) + summarize(sir, "sir", n))

        df.to_csv(RESULTS_DIR / f"strategy_sweep_{dataset}.csv", index=False)
        plot(df, dataset, RESULTS_DIR / f"strategy_sweep_{dataset}.png")
        print(f"Saved strategy_sweep_{dataset}.csv and .png to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
