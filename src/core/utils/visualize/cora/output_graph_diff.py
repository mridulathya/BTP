import numpy as np
import pickle
import scipy.sparse as sp
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from matplotlib.collections import LineCollection

# =========================
# PATHS (EDIT IF NEEDED)
# =========================
DATA_DIR = "/mnt/d/IIT-BHU Engg/CSE-SEM6/BTP/ce_wage/IDGL/data/cora"
OUT_DIR  = "/mnt/d/IIT-BHU Engg/CSE-SEM6/BTP/ce_wage/IDGL/out/cora/idgl_run"
RAW_ADJ_PATH = OUT_DIR + "/cora_idgl_raw_adj.npy"

np.random.seed(42)

# =========================
# LOAD CORA (CORRECT WAY)
# =========================
def load_cora():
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

    # Full feature matrix
    X = sp.vstack((allx, tx)).tolil().toarray()

    # Labels
    y = np.vstack((ally, ty))
    labels = y.argmax(axis=1)

    # Adjacency
    N = X.shape[0]
    A = np.zeros((N, N))
    for i, nbrs in graph.items():
        for j in nbrs:
            A[i, j] = 1
            A[j, i] = 1

    return X, labels, A

# =========================
# EDGE DRAWING (SAFE)
# =========================
def draw_edges(ax, pos, A, alpha=0.02, lw=0.3):
    edges = []
    N = A.shape[0]
    for i in range(N):
        for j in range(i):
            if A[i, j] > 0:
                edges.append([pos[i], pos[j]])

    lc = LineCollection(edges, colors="black", linewidths=lw, alpha=alpha)
    ax.add_collection(lc)

# =========================
# MAIN
# =========================
print("Loading data...")
X, labels, A_init = load_cora()
A_learned = np.load(RAW_ADJ_PATH)

print("Running t-SNE...")
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
Z = tsne.fit_transform(X)   # same projection for fair comparison

# Strong-edge filtering for learned graph
strong_thresh = np.percentile(A_learned[A_learned > 0], 99.5)
A_learned_strong = (A_learned >= strong_thresh).astype(int)

# =========================
# PLOT
# =========================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# (a) Initial graph
ax = axes[0]
draw_edges(ax, Z, A_init, alpha=0.015, lw=0.2)
ax.scatter(Z[:, 0], Z[:, 1], c=labels, s=8, cmap="tab10")
ax.set_title(r"(a) Initial graph $A^{(0)}$", fontsize=14)
ax.axis("off")

# (b) Learned graph
ax = axes[1]
draw_edges(ax, Z, A_learned_strong, alpha=0.07, lw=0.6)
ax.scatter(Z[:, 0], Z[:, 1], c=labels, s=8, cmap="tab10")
ax.set_title(r"(b) Learned graph $A^{(t)}$", fontsize=14)
ax.axis("off")

plt.tight_layout()
plt.show()
