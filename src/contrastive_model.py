# src/contrastive_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.image_encoder import ImageEncoder
from src.text_encoder import TextEncoder

class CLIPLikeModel(nn.Module):
    def __init__(self, embed_dim=256, image_pretrained=True, text_model_name="ai4bharat/IndicBERTv2-MLM-only"):
        super().__init__()
        self.img_encoder = ImageEncoder(embed_dim=embed_dim, pretrained=image_pretrained)
        self.txt_encoder = TextEncoder(embed_dim=embed_dim, model_name=text_model_name)

    def forward(self, images, input_ids, attention_mask):
        img_emb = self.img_encoder(images)           # (B, D)
        txt_emb = self.txt_encoder(input_ids, attention_mask)  # (B, D)
        return img_emb, txt_emb

def contrastive_loss(img_emb, txt_emb, temperature=0.07):
    """
    InfoNCE loss symmetric.
    img_emb: (B, D)
    txt_emb: (B, D)
    """
    logits = img_emb @ txt_emb.T / temperature  # (B, B)
    labels = torch.arange(logits.size(0)).to(logits.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)
    return (loss_i + loss_t) / 2
