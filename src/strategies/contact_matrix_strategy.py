"""Contact-matrix (group-level) targeting: low-privacy class strategy.

Builds the class-by-class contact matrix C where C[a, b] is the average
number of contacts a student in class `a` has with students in class `b`,
ranks classes by their row sum (mean total contacts per student in that
class), and vaccinates randomly within the highest-contact classes first.
"""

import random
from collections import defaultdict

import numpy as np

from src.strategies.registry import register


@register("contact_matrix")
def select(graph, n_doses, rng=None):
    rng = rng or random.Random()

    # 1. Group students by their class label
    class_to_nodes = defaultdict(list)
    for node in graph.nodes:
        cls = graph.nodes[node].get("class", "UNKNOWN")
        class_to_nodes[cls].append(node)

    classes = sorted(class_to_nodes.keys())
    idx = {cls: i for i, cls in enumerate(classes)}
    k = len(classes)

    # 2. Build contact matrix C: C[a, b] = mean contacts from class a to class b
    contact_matrix = np.zeros((k, k), dtype=float)
    for u, v in graph.edges:
        a = idx[graph.nodes[u].get("class", "UNKNOWN")]
        b = idx[graph.nodes[v].get("class", "UNKNOWN")]
        contact_matrix[a, b] += 1.0
        contact_matrix[b, a] += 1.0

    for i, cls in enumerate(classes):
        contact_matrix[i] /= len(class_to_nodes[cls])

    # 3. Rank classes by row sum (average total contacts per student in each class)
    row_sums = contact_matrix.sum(axis=1)
    ranked_classes = [cls for _, cls in sorted(zip(row_sums, classes), reverse=True)]

    # 4. Vaccinate randomly inside the top-ranked classes until doses run out
    vaccinated = set()
    remaining = n_doses
    for cls in ranked_classes:
        if remaining <= 0:
            break
        members = class_to_nodes[cls]
        if len(members) <= remaining:
            vaccinated.update(members)
            remaining -= len(members)
        else:
            vaccinated.update(rng.sample(members, remaining))
            remaining = 0

    return vaccinated