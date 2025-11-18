# src/image_encoder.py
import torch
import torch.nn as nn
from torchvision import models

class ImageEncoder(nn.Module):
    def __init__(self, embed_dim=256, pretrained=True):
        super().__init__()
        # Load ResNet18
        self.backbone = models.resnet18(pretrained=pretrained)
        in_features = self.backbone.fc.in_features
        # Replace head with projection
        self.backbone.fc = nn.Identity()
        self.proj = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, x):
        x = self.backbone(x)          # (B, in_features)
        x = self.proj(x)              # (B, embed_dim)
        x = nn.functional.normalize(x, dim=-1)
        return x
