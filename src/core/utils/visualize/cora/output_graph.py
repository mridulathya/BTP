import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from matplotlib.collections import LineCollection

# =========================
# PATHS (EDIT IF NEEDED)
# =========================
DATA_DIR = "/mnt/d/IIT-BHU Engg/CSE-SEM6/BTP/ce_wage/IDGL/data/cora"
OUT_DIR  = "/mnt/d/IIT-BHU Engg/CSE-SEM6/BTP/ce_wage/IDGL/out/cora/idgl_run"

RAW_ADJ_PATH = OUT_DIR + "/cora_idgl_raw_adj.npy"


# =========================
# LOAD CORA (CORRECT WAY)
# =========================
def load_cora():
    import pickle
    import numpy as np
    import scipy.sparse as sp

    # Load pickled files (Python2 → Python3 safe)
    with open(DATA_DIR + "/ind.cora.allx", "rb") as f:
        allx = pickle.load(f, encoding="latin1")

    with open(DATA_DIR + "/ind.cora.tx", "rb") as f:
        tx = pickle.load(f, encoding="latin1")

    with open(DATA_DIR + "/ind.cora.ally", "rb") as f:
        ally = pickle.load(f, encoding="latin1")

    with open(DATA_DIR + "/ind.cora.ty", "rb") as f:
        ty = pickle.load(f, encoding="latin1")

    with open(DATA_DIR + "/ind.cora.graph", "rb") as f:
        graph = pickle.load(f, encoding="latin1")

    # Combine features
    X = sp.vstack((allx, tx)).tolil()
    X = X.toarray()

    # Combine labels
    y = np.vstack((ally, ty))
    labels = y.argmax(axis=1)

    # Build adjacency
    N = X.shape[0]
    A = np.zeros((N, N))

    for i, nbrs in graph.items():
        for j in nbrs:
            A[i, j] = 1
            A[j, i] = 1

    return X, labels, A

# =========================
# EDGE DRAWING
# =========================
def draw_edges(ax, pos, A, alpha=0.02):
    edges = []
    N = A.shape[0]
    for i in range(N):
        for j in range(i):
            if A[i, j] > 0:
                edges.append([pos[i], pos[j]])

    lc = LineCollection(edges, colors="black", linewidths=0.3, alpha=alpha)
    ax.add_collection(lc)


# =========================
# MAIN
# =========================
print("Loading data...")
X, labels, A_init = load_cora()
A_learned = np.load(RAW_ADJ_PATH)

print("Running t-SNE...")
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
Z_init = tsne.fit_transform(X)
Z_learned = tsne.fit_transform(X)  # proxy for learned embeddings


# =========================
# PLOT
# =========================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# (a) Initial graph
ax = axes[0]
draw_edges(ax, Z_init, A_init)
ax.scatter(
    Z_init[:, 0], Z_init[:, 1],
    c=labels, s=8, cmap="tab10"
)
ax.set_title(r"(a) Initial graph $A^{(0)}$")
ax.axis("off")

# (b) Learned graph
ax = axes[1]
threshold = np.percentile(A_learned[A_learned > 0], 99)
draw_edges(ax, Z_learned, A_learned >= threshold)
ax.scatter(
    Z_learned[:, 0], Z_learned[:, 1],
    c=labels, s=8, cmap="tab10"
)
ax.set_title(r"(b) Learned graph $A^{(t)}$")
ax.axis("off")

plt.tight_layout()
plt.show()
