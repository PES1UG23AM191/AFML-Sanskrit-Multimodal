# AFML-Sanskrit-Multimodal

### Multimodal Image–Text Retrieval for Sanskrit Using CLIP-Style Contrastive Learning - Self-Supervised Multimodal Embeddings for Sanskrit

**AFML Course Project | PES University**

Namith B U : PES1UG23AM178

Nikhil P S : PES1UG23AM191

Nithin K S : PES1UG23AM195

Omkar Raut : PES1UG23AM198

Under guidance of - Anagha Kini

---

## Overview

Traditional OCR models struggle with Sanskrit—especially handwritten, stylized, or low-quality text.
Our project builds a **CLIP-style multimodal embedding model** that learns to *match*:

📸 **Image of Sanskrit text** ↔ **Digital Sanskrit text line**

Instead of character recognition, the system learns a **shared embedding space** for both images and text.
This makes the model **far more robust than OCR**, especially for visually complex Indic scripts.

We train the model using:

- **Synthetic Sanskrit images** (automatically generated)
- **Printed scans**
- **Handwritten samples**

---

## Key Features

- **Automatic synthetic Sanskrit image generation**
- **Dual Encoder Architecture**
  - ResNet-18 → Image Embeddings
  - IndicBERT → Text Embeddings
- **CLIP-style contrastive training (InfoNCE loss)**
- **Image → Text and Text → Image retrieval**
- **t-SNE visualization of embedding space**
- **Extensible to low-resource Indic scripts** (Tulu, Old Kannada, Pali, etc.)

---

## Repository Structure

AFML-Sanskrit-Multimodal/
│
├── src/
│ ├── image_encoder.py
│ ├── text_encoder.py
│ ├── dataset_loader.py
│ ├── contrastive_model.py
│ ├── retrieval.py
│ ├── utils.py
│
├── notebooks/
│ ├── training_colab.ipynb
│ ├── retrieval_demo.ipynb
│
├── data/
│ ├── README.md
│
├── results/
│ ├── tsne_plot.png
│ ├── sample_retrievals.png - Pending
│
├── README.md
├── requirements.txt
