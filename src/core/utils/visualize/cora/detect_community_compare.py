import numpy as np
import pickle
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

# =====================================================
# Old-library safety
# =====================================================
np.random.seed(42)   # controls randomness (NO seed= anywhere)

# =========================
# PATHS
# =========================
DATA_DIR = "/mnt/d/IIT-BHU Engg/CSE-SEM6/BTP/ce_wage/IDGL/data/cora"
OUT_DIR  = "/mnt/d/IIT-BHU Engg/CSE-SEM6/BTP/ce_wage/IDGL/out/cora/idgl_run"
RAW_ADJ_PATH = OUT_DIR + "/cora_idgl_raw_adj.npy"

# =========================
# LOAD INITIAL CORA GRAPH
# =========================
def load_initial_graph():
    with open(DATA_DIR + "/ind.cora.graph", "rb") as f:
        graph = pickle.load(f, encoding="latin1")

    N = max(graph.keys()) + 1
    A = np.zeros((N, N), dtype=int)

    for i, nbrs in graph.items():
        for j in nbrs:
            A[i, j] = 1
            A[j, i] = 1

    return A

# =========================
# COMMUNITY DETECTION
# =========================
def detect_communities(G):
    comms = nx.algorithms.community.label_propagation_communities(G)
    node2comm = {}
    for cid, nodes in enumerate(comms):
        for n in nodes:
            node2comm[n] = cid
    return node2comm

# =========================
# DRAW GRAPH MANUALLY (NO nx.draw)
# =========================
def draw_graph(ax, A, title):
    G = nx.from_numpy_array(A)
    node2comm = detect_communities(G)

    # -------- Force-directed layout (safe) --------
    pos = nx.spring_layout(G, k=1.2, iterations=200)

    # -------- Prepare edges --------
    intra_edges = []
    inter_edges = []

    for u, v in G.edges():
        p1, p2 = pos[u], pos[v]
        if node2comm[u] == node2comm[v]:
            intra_edges.append([p1, p2])
        else:
            inter_edges.append([p1, p2])

    # -------- Draw inter-community edges --------
    if inter_edges:
        lc_inter = LineCollection(
            inter_edges,
            colors="gray",
            linewidths=0.3,
            alpha=0.2,
            linestyles="dashed"
        )
        ax.add_collection(lc_inter)

    # -------- Draw intra-community edges --------
    if intra_edges:
        lc_intra = LineCollection(
            intra_edges,
            colors="black",
            linewidths=1.0,
            alpha=0.8
        )
        ax.add_collection(lc_intra)

    # -------- Draw nodes --------
    comm_ids = list(set(node2comm.values()))
    cmap = plt.cm.get_cmap("tab10", len(comm_ids))
    node_colors = [cmap(node2comm[n]) for n in G.nodes()]

    xy = np.array([pos[n] for n in G.nodes()])
    ax.scatter(xy[:, 0], xy[:, 1], c=node_colors, s=40)

    ax.set_title(title, fontsize=14)
    ax.axis("off")

# =========================
# MAIN
# =========================
print("Loading graphs...")

A_init = load_initial_graph()
A_learned = np.load(RAW_ADJ_PATH)

# Keep only strongest learned edges
thr = np.percentile(A_learned[A_learned > 0], 99.5)
A_learned = (A_learned >= thr).astype(int)

# =========================
# PLOT
# =========================
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

draw_graph(
    axes[0],
    A_init,
    "(a) Communities in Initial Graph $A^{(0)}$"
)

draw_graph(
    axes[1],
    A_learned,
    "(b) Communities in Learned Graph $A^{(t)}$"
)

plt.tight_layout()
plt.show()
