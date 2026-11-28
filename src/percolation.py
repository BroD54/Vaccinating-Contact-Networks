"""Bond-percolation based epidemic outbreak size on a contact network.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

import networkx as nx


def vaccinate(graph: nx.Graph, vaccinated: Iterable) -> nx.Graph:
    """Return the subgraph of susceptibles: `graph` with `vaccinated` nodes removed."""
    vaccinated = set(vaccinated)
    return graph.subgraph(n for n in graph.nodes if n not in vaccinated).copy()


def percolate_edges(graph: nx.Graph, transmissibility: float, rng: random.Random) -> nx.Graph:
    """Keep each edge of `graph` independently with probability `transmissibility`."""
    occupied = nx.Graph()
    occupied.add_nodes_from(graph.nodes)
    occupied.add_edges_from(
        (u, v) for u, v in graph.edges if rng.random() < transmissibility
    )
    return occupied


def outbreak_size(
    susceptible_graph: nx.Graph, transmissibility: float, seed_node, rng: random.Random
) -> int:
    """Size of the outbreak (including the seed) if `seed_node` is the index case.

    `susceptible_graph` should already have vaccinated nodes removed (see
    `vaccinate`). Returns 0 if the seed itself is not in the graph, i.e. was
    vaccinated.
    """
    if seed_node not in susceptible_graph:
        return 0
    occupied = percolate_edges(susceptible_graph, transmissibility, rng)
    return len(nx.node_connected_component(occupied, seed_node))


def simulate_outbreaks(
    graph: nx.Graph,
    transmissibility: float,
    vaccinated: Iterable = (),
    trials: int = 200,
    seed: int | None = None,
) -> list[int]:
    """Monte Carlo outbreak sizes over random index cases drawn from the full population.

    Each trial draws a uniformly random index case from every individual
    (vaccinated people included, since vaccinating someone can "use up" a
    potential index case who simply never falls ill) and percolates the
    susceptible subgraph once. Returns the list of outbreak sizes, one per
    trial, so callers can take means, medians, or epidemic probabilities.
    """
    rng = random.Random(seed)
    susceptible_graph = vaccinate(graph, vaccinated)
    population = list(graph.nodes)
    return [
        outbreak_size(susceptible_graph, transmissibility, rng.choice(population), rng)
        for _ in range(trials)
    ]
