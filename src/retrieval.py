# src/retrieval.py
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def embed_corpus(model, dataloader, device="cuda"):
    """
    Compute and return embeddings for all images and texts from a dataloader.
    Returns:
        img_embs: numpy array (N, D)
        txt_embs: numpy array (N, D)
        texts: list of text strings
        img_paths: list of image paths
    """
    model.eval()
    img_list, txt_list, img_embs, txt_embs, img_paths = [], [], [], [], []
    with torch.no_grad():
        for img, input_ids, attention_mask, text, path in dataloader:
            img = img.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            e_i, e_t = model(img, input_ids, attention_mask)
            img_embs.append(e_i.cpu().numpy())
            txt_embs.append(e_t.cpu().numpy())
            txt_list.extend(list(text))
            img_paths.extend(list(path))
    img_embs = np.vstack(img_embs)
    txt_embs = np.vstack(txt_embs)
    return img_embs, txt_embs, txt_list, img_paths

def retrieve_text_for_image(img_emb, txt_embs, texts, topk=5):
    sims = cosine_similarity(img_emb.reshape(1,-1), txt_embs)[0]
    idx = sims.argsort()[-topk:][::-1]
    return [(texts[i], float(sims[i])) for i in idx]

def retrieve_image_for_text(txt_emb, img_embs, img_paths, topk=5):
    sims = cosine_similarity(txt_emb.reshape(1,-1), img_embs)[0]
    idx = sims.argsort()[-topk:][::-1]
    return [(img_paths[i], float(sims[i])) for i in idx]
