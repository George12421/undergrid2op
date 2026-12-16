"""Optional causality images. Arrows j -> i iff B[i,j] nonzero."""
from pathlib import Path
import numpy as np


def save_causal_graph(B, filename: Path, threshold=0.05):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    n = B.shape[0]
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    for target, source in zip(*np.where(np.abs(B) > threshold)):
        if source != target:
            graph.add_edge(int(source), int(target), weight=float(B[target, source]))
    if not graph.edges:
        return
    filename.parent.mkdir(parents=True, exist_ok=True)
    layout = nx.spring_layout(graph, seed=2024)
    weights = np.array([graph[u][v]["weight"] for u, v in graph.edges])
    plt.figure(figsize=(12, 10))
    nx.draw_networkx(graph, layout, node_size=170, font_size=6,
                     arrowsize=8, with_labels=True,
                     edge_color=weights, edge_cmap=plt.cm.coolwarm,
                     width=0.7, alpha=0.8)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=180)
    plt.close()
