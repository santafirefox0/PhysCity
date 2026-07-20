import numpy as np



def knn_adjacency(coords, k=8, self_loop=True):
    coords = np.asarray(coords, dtype=np.float32)
    dist = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(dist, axis=1)[:, 1:k+1]
    n = coords.shape[0]
    adj = np.zeros((n, n), dtype=np.float32)
    rows = np.arange(n)[:, None]
    adj[rows, idx] = 1.0
    adj = np.maximum(adj, adj.T)
    if self_loop:
        np.fill_diagonal(adj, 1.0)
    return normalize_adj(adj)

def normalize_adj(adj):
    adj = np.asarray(adj, dtype=np.float32)
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.power(np.maximum(deg, 1e-6), -0.5)
    return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]

def graph_split(num_nodes, train_ratio=0.6, val_ratio=0.2):
    ids = np.arange(num_nodes)
    n_train = int(num_nodes * train_ratio)
    n_val = int(num_nodes * val_ratio)
    return ids[:n_train], ids[n_train:n_train+n_val], ids[n_train+n_val:]
