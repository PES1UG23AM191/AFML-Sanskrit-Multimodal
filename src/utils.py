# src/utils.py
import os
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)

def load_model(model, path, device="cuda"):
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

def plot_tsne(img_embs, txt_embs, out_path="results/tsne_plot.png", sample=1000):
    # subsample for speed
    n = min(sample, img_embs.shape[0])
    idx = np.random.choice(img_embs.shape[0], n, replace=False)
    emb = np.vstack([img_embs[idx], txt_embs[idx]])
    labels = ["img"]*n + ["txt"]*n
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embs2d = tsne.fit_transform(emb)
    im2d = embs2d[:n]
    tx2d = embs2d[n:]
    plt.figure(figsize=(6,6))
    plt.scatter(im2d[:,0], im2d[:,1], alpha=0.6, label='image', s=10)
    plt.scatter(tx2d[:,0], tx2d[:,1], alpha=0.6, label='text', s=10)
    plt.legend()
    plt.title("t-SNE of image and text embeddings")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print("Saved t-SNE plot to", out_path)
