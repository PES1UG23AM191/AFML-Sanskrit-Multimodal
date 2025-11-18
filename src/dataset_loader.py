# src/dataset_loader.py
import os
import random
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoTokenizer

# Helper: generate synthetic images from a list of Sanskrit lines
def generate_synthetic_dataset(output_dir="data/synthetic", csv_path="data/synthetic_labels.csv",
                               texts=None, font_path="/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
                               img_size=(400,80), per_text=5):
    """
    Generates synthetic images for each text in 'texts'.
    per_text: how many variants per text (different x-offset, jitter)
    """
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    if texts is None:
        texts = [
            "श्रीभगवानुवाच",
            "कर्मण्येवाधिकारस्ते",
            "मा फलेषु कदाचन",
            "योगस्थः कुरु कर्माणि",
            "धर्मक्षेत्रे कुरुक्षेत्रे"
        ]
    try:
        font = ImageFont.truetype(font_path, 40)
    except Exception as e:
        print("Font load failed:", e)
        font = ImageFont.load_default()

    idx = 0
    for t in texts:
        for k in range(per_text):
            img = Image.new("RGB", img_size, (255,255,255))
            draw = ImageDraw.Draw(img)
            # jitter position
            x = 10 + random.randint(-5,5)
            y = 10 + random.randint(-5,5)
            draw.text((x,y), t, font=font, fill=(0,0,0))
            fname = f"synthetic_{idx:05d}.png"
            path = os.path.join(output_dir, fname)
            img.save(path)
            rows.append({"image_path": path, "text": t})
            idx += 1
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"Generated {len(df)} synthetic images in {output_dir}")
    return csv_path

# Dataset class for image-text pairs
class SanskritPairsDataset(Dataset):
    def __init__(self, csv_file, tokenizer_name=None, max_length=32, img_size=(224,224)):
        self.df = pd.read_csv(csv_file)
        self.transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])
        ])
        if tokenizer_name is None:
            tokenizer_name = "ai4bharat/IndicBERTv2-MLM-only"
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        except Exception as e:
            print("Tokenizer load failed, using 'bert-base-multilingual-cased'", e)
            self.tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['image_path']).convert('RGB')
        img = self.transform(img)
        encoding = self.tokenizer(row['text'], padding='max_length', truncation=True, max_length=self.max_length, return_tensors='pt')
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        return img, input_ids, attention_mask, row['text'], row['image_path']
