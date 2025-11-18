# src/text_encoder.py
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

class TextEncoder(nn.Module):
    def __init__(self, embed_dim=256, model_name="ai4bharat/IndicBERTv2-MLM-only"):
        super().__init__()
        self.model_name = model_name
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.encoder = AutoModel.from_pretrained(model_name)
            hidden_size = self.encoder.config.hidden_size
        except Exception as e:
            # fallback to multilingual BERT if Indic model unavailable
            print("Warning: IndicBERT load failed, falling back to bert-base-multilingual-cased.", e)
            self.model_name = "bert-base-multilingual-cased"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.encoder = AutoModel.from_pretrained(self.model_name)
            hidden_size = self.encoder.config.hidden_size

        self.proj = nn.Sequential(
            nn.Linear(hidden_size, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, input_ids, attention_mask):
        # input_ids: (B, L)
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # mean-pool last hidden states
        last_hidden = outputs.last_hidden_state  # (B, L, H)
        mask = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden * mask).sum(1)
        denom = mask.sum(1).clamp(min=1e-9)
        pooled = summed / denom  # (B, H)
        x = self.proj(pooled)
        x = nn.functional.normalize(x, dim=-1)
        return x
