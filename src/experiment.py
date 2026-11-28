"""Head-to-head comparison of vaccination strategies via percolation/SIR sweeps.

Runs every strategy in `src.strategies.STRATEGIES` (or an explicit subset)
across a sweep of dose counts.
"""

from __future__ import annotations

import random
import statistics as stats
from collections.abc import Iterable
from dataclasses import dataclass

import networkx as nx
import pandas as pd

from src.percolation import outbreak_size
from src.percolation import vaccinate as isolate_susceptible
from src.sir import run_sir
from src.strategies.registry import SelectFn


@dataclass
class SweepResult:
    strategy: str
    n_doses: int
    population: int
    outbreak_sizes: list[int]

    @property
    def coverage(self) -> float:
        return self.n_doses / self.population

    @property
    def mean_fraction_infected(self) -> float:
        return stats.mean(self.outbreak_sizes) / self.population


def doses_for_coverage(graph: nx.Graph, coverages: Iterable[float]) -> list[int]:
    """Convert vaccination-coverage fractions (e.g. 0.1 for 10%) to dose counts."""
    n = graph.number_of_nodes()
    return [round(c * n) for c in coverages]


def percolation_sweep(
    graph: nx.Graph,
    dose_counts: Iterable[int],
    transmissibility: float,
    strategies: dict[str, SelectFn] | None = None,
    trials: int = 200,
    seed: int | None = None,
) -> list[SweepResult]:
    """Sweep every strategy across `dose_counts`, re-drawing who gets
    vaccinated on every trial (not just the index case and the percolation
    draw). Strategies that are deterministic given `n_doses` (e.g. degree
    ranking) just return the same set each time, so this costs them a little
    extra recomputation but changes nothing about their results; strategies
    that are themselves random (e.g. `random_strategy`) get their variance
    honestly represented instead of being pinned to one lucky/unlucky draw.
    """
    if strategies is None:
        from src.strategies import STRATEGIES as strategies

    n = graph.number_of_nodes()
    population = list(graph.nodes)
    rng = random.Random(seed)
    results = []
    for name, select in strategies.items():
        for n_doses in dose_counts:
            sizes = []
            for _ in range(trials):
                vaccinated = select(graph, n_doses, rng)
                susceptible_graph = isolate_susceptible(graph, vaccinated)
                seed_node = rng.choice(population)
                sizes.append(outbreak_size(susceptible_graph, transmissibility, seed_node, rng))
            results.append(
                SweepResult(strategy=name, n_doses=n_doses, population=n, outbreak_sizes=sizes)
            )
    return results


def sir_sweep(
    graph: nx.Graph,
    dose_counts: Iterable[int],
    beta: float,
    gamma: float,
    strategies: dict[str, SelectFn] | None = None,
    trials: int = 200,
    max_steps: int = 1000,
    seed: int | None = None,
) -> list[SweepResult]:
    """Same re-draw-per-trial approach as `percolation_sweep`, for SIR."""
    if strategies is None:
        from src.strategies import STRATEGIES as strategies

    n = graph.number_of_nodes()
    population = list(graph.nodes)
    rng = random.Random(seed)
    results = []
    for name, select in strategies.items():
        for n_doses in dose_counts:
            sizes = []
            for _ in range(trials):
                vaccinated = select(graph, n_doses, rng)
                seed_node = rng.choice(population)
                result = run_sir(graph, beta, gamma, seed_node, vaccinated, max_steps, rng)
                sizes.append(result["infected_total"])
            results.append(
                SweepResult(strategy=name, n_doses=n_doses, population=n, outbreak_sizes=sizes)
            )
    return results


def to_dataframe(results: list[SweepResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "strategy": r.strategy,
                "n_doses": r.n_doses,
                "coverage": r.coverage,
                "mean_fraction_infected": r.mean_fraction_infected,
            }
            for r in results
        ]
    )
