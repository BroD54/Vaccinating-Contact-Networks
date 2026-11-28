"""Loading SocioPatterns high-school contact data into pandas/networkx objects.

Raw format (tab-separated, no header), from
https://sociopatterns.org/datasets/high-school-dynamic-contact-networks/:
  contacts file: timestamp, i, j, class_i, class_j   (one row per 20s contact interval)
  metadata file: id, class, gender
"""

from pathlib import Path

import networkx as nx
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

DATASETS = {
    "thiers_2011": {
        "contacts": RAW_DIR / "thiers_2011.csv",
        "metadata": RAW_DIR / "thiers_2011_meta.csv",
    },
    "thiers_2012": {
        "contacts": RAW_DIR / "thiers_2012.csv",
        "metadata": RAW_DIR / "thiers_2012_meta.csv",
    },
}

CONTACT_INTERVAL_SECONDS = 20


def load_contacts(name: str) -> pd.DataFrame:
    path = DATASETS[name]["contacts"]
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["t", "i", "j", "class_i", "class_j"],
    )


def load_metadata(name: str) -> pd.DataFrame:
    path = DATASETS[name]["metadata"]
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["id", "class", "gender"],
    ).set_index("id")


def build_contact_graph(contacts: pd.DataFrame, metadata: pd.DataFrame | None = None) -> nx.Graph:
    """Aggregate contact events into a static weighted graph.

    Edge weight is the total contact duration in seconds (number of 20sec
    intervals observed between a pair, across the whole recording).
    """
    counts = contacts.groupby(["i", "j"]).size()
    graph = nx.Graph()
    for (i, j), count in counts.items():
        duration = int(count) * CONTACT_INTERVAL_SECONDS
        if graph.has_edge(i, j):
            graph[i][j]["weight"] += duration
        else:
            graph.add_edge(i, j, weight=duration)

    if metadata is not None:
        for node in graph.nodes:
            if node in metadata.index:
                graph.nodes[node]["class"] = metadata.loc[node, "class"]
                graph.nodes[node]["gender"] = metadata.loc[node, "gender"]

    return graph


def load_graph(name: str) -> nx.Graph:
    contacts = load_contacts(name)
    metadata = load_metadata(name)
    return build_contact_graph(contacts, metadata)
