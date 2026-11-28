"""Describe a contact network as a whole: summary stats, a network drawing,
and a degree-distribution plot, saved under `results/`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from src.reporting import RESULTS_DIR


@dataclass
class NetworkSummary:
    dataset: str
    n_nodes: int
    n_edges: int
    density: float
    mean_degree: float
    max_degree: int
    min_degree: int
    mean_square_degree: float
    epidemic_threshold: float  # Tc = <k> / (<k^2> - <k>), configuration-model approximation
    average_clustering: float
    is_connected: bool
    n_components: int


def summarize(graph: nx.Graph, dataset: str) -> NetworkSummary:
    n = graph.number_of_nodes()
    degrees = [d for _, d in graph.degree()]
    k_mean = sum(degrees) / n
    k2_mean = sum(d * d for d in degrees) / n
    return NetworkSummary(
        dataset=dataset,
        n_nodes=n,
        n_edges=graph.number_of_edges(),
        density=nx.density(graph),
        mean_degree=k_mean,
        max_degree=max(degrees),
        min_degree=min(degrees),
        mean_square_degree=k2_mean,
        epidemic_threshold=k_mean / (k2_mean - k_mean),
        average_clustering=nx.average_clustering(graph),
        is_connected=nx.is_connected(graph),
        n_components=nx.number_connected_components(graph),
    )


def _plot_network(graph: nx.Graph, summary: NetworkSummary, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    pos = nx.spring_layout(graph, seed=7, weight="weight")
    degrees = dict(graph.degree())
    node_sizes = [20 + 3 * degrees[node] for node in graph.nodes]
    node_colors = [degrees[node] for node in graph.nodes]

    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.15, width=0.5)
    nodes = nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_size=node_sizes, node_color=node_colors, cmap="viridis"
    )
    fig.colorbar(nodes, ax=ax, label="degree", shrink=0.8)
    ax.set_title(f"{summary.dataset}  (N={summary.n_nodes}, {summary.n_edges} edges)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_degree_distribution(graph: nx.Graph, summary: NetworkSummary, path: Path) -> None:
    degrees = [d for _, d in graph.degree()]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = range(0, max(degrees) + 5, 5)
    ax.hist(degrees, bins=bins, color="#2a78d6", edgecolor="white")
    ax.axvline(
        summary.mean_degree, color="#eb6834", linestyle="--", label=f"mean = {summary.mean_degree:.1f}"
    )
    ax.set_xlabel("Degree")
    ax.set_ylabel("Number of people")
    ax.set_title(f"{summary.dataset} degree distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_network_report(graph: nx.Graph, dataset: str) -> Path:
    """Save `network.png`, `degree_distribution.png`, and `summary.json`
    under `results/<dataset>_network/`. Returns that folder.
    """
    summary = summarize(graph, dataset)
    run_dir = RESULTS_DIR / f"{dataset}_network"
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2))
    _plot_network(graph, summary, run_dir / "network.png")
    _plot_degree_distribution(graph, summary, run_dir / "degree_distribution.png")

    return run_dir
