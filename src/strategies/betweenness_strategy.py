"""Betweenness-centrality targeting: global bridge-node strategy.

Vaccinates the `n_doses` individuals with the highest shortest-path
betweenness centrality in the full contact network. Requires global
network topology (highest information / privacy cost).
"""

import networkx as nx

from src.strategies.registry import register

_cache = {"graph": None, "ranked": None}


@register("betweenness")
def select(graph, n_doses, rng=None):
    if _cache["graph"] is not graph:
        centrality = nx.betweenness_centrality(graph)
        _cache["ranked"] = sorted(
            graph.nodes, key=lambda node: centrality[node], reverse=True
        )
        _cache["graph"] = graph
    return set(_cache["ranked"][:n_doses])