
"""Betweenness-centrality targeting: global bridge-node strategy.

Vaccinates the `n_doses` individuals with the highest shortest-path
betweenness centrality in the full contact network. Requires global
network topology (highest information / privacy cost).
"""


import networkx as nx

from src.strategies.registry import register

@register("betweenness")
def select(graph, n_doses, rng=None):
    centrality = nx.betweenness_centrality(graph)
    ranked = sorted(graph.nodes, key=lambda node: centrality[node], reverse=True)
    return set(ranked[:n_doses])
