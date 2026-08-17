"""Visualization utils."""
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx


def print_image(img):
    """
    Print a small srgb image array in the terminal using ANSI color codes.
    """
    img_arr = np.asarray(img)

    plt.figure(figsize=(3, 3))
    plt.imshow(img_arr, cmap="gray")
    plt.axis("off")
    plt.show()


def print_conngraph(color_count, rgbs, adjs, sims, cons, weights, valid_edges, figsize=(10, 8), labels: bool = True):
    """Print connectivity graph using data from RampExtractor."""
    # Construct graph
    graph = nx.Graph()
    graph.add_nodes_from(range(color_count))
    graph.add_edges_from([
        (u, v, {
            "adjacency": adjs[u, v],
            "similarity": sims[u, v],
            "contour": cons[u, v],
            "weight": weights[u, v]
        })
        for u, v in np.argwhere(valid_edges)
        if u < v
    ])

    _, ax = plt.subplots(figsize=figsize)
    pos = nx.kamada_kawai_layout(graph, weight=None)

    # Create a node colors list from color groups
    node_colors = []
    for node in graph.nodes:
        r, g, b = rgbs[node]
        node_colors.append(f"#{r:02X}{g:02X}{b:02X}")

    # Draw all nodes at once with their respective colors
    nx.draw_networkx_nodes(
        graph, pos,
        node_size=500,
        node_color=node_colors,
        ax=ax
    )

    # Separate relevant and irrelevant edges
    relevant_edges = [
        (u, v) for (u, v) in graph.edges
        if graph.edges[u, v]["adjacency"] > 0
    ]
    irrelevant_edges = [
        (u, v) for (u, v) in graph.edges
        if not graph.edges[u, v]["adjacency"] > 0
    ]

    # Draw adjacent edges in green
    if relevant_edges:
        nx.draw_networkx_edges(
            graph, pos,
            edgelist=relevant_edges,
            edge_color='green',
            width=1.5,
            alpha=0.6,
            ax=ax
        )

    # Draw nonadjacent edges in orange
    if irrelevant_edges:
        nx.draw_networkx_edges(
            graph, pos,
            edgelist=irrelevant_edges,
            edge_color='orange',
            width=1.5,
            alpha=0.6,
            ax=ax
        )

    if labels:
        edge_labels = {}
        for u, v in graph.edges:
            adj = f"{graph.edges[u, v].get("adjacency", 0):.3f}"
            sim = f"{graph.edges[u, v].get("similarity", 0):.3f}"
            con = f"{graph.edges[u, v].get("contour", 0):.3f}"
            weight = f"{graph.edges[u, v].get("weight", 0):.3f}"
            edge_labels[(u, v)] = f"A: {adj}\nS: {sim}\nC: {con}\nW: {weight}"
        nx.draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=edge_labels,
            font_size=6,
            rotate=False,
            ax=ax,
        )

    ax.set_axis_off()


def print_clusters(rgbs, clusters):
    """Print ramps as clusters."""
    for idx, cluster in enumerate(clusters):
        print(f"Cluster {idx}:")
        print(f"Coverage {cluster["primary_ramp"][1]}:")
        print_image(rgbs[cluster["primary_ramp"][0]].reshape(1, -1, 3))

        for jdx, aux in enumerate(cluster["auxiliary_ramps"]):
            print(f"Auxiliary {jdx}:")
            print(f"Coverage {aux[1]}:")
            print_image(rgbs[aux[0]].reshape(1, -1, 3))
