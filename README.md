# DSAI 490 — Assignment 1: Representation Learning with AE & VAE

> Comparing Autoencoders (AE) and Variational Autoencoders (VAE) on the **Medical MNIST** dataset across 6 imaging modalities.

---

## Overview

This project implements and compares two deep representation learning architectures:

- **AE (Autoencoder)** — standard deterministic encoder-decoder
- **VAE (Variational Autoencoder)** — probabilistic bottleneck with KL regularisation

Both models share the same convolutional backbone and are trained on 6 medical imaging regions from the [Medical MNIST dataset](https://www.kaggle.com/datasets/andrewmvd/medical-mnist).

---

## Dataset

| Region | Train Samples | Val Samples |
|--------|-------------|-------------|
| AbdomenCT | 8,500 | 1,500 |
| BreastMRI | 7,611 | 1,343 |
| CXR (Chest X-Ray) | 8,500 | 1,500 |
| ChestCT | 8,500 | 1,500 |
| Hand | 8,500 | 1,500 |
| HeadCT | 8,500 | 1,500 |

Image size: **64×64×3 RGB**. Source: `andrewmvd/medical-mnist` on Kaggle.

---

## Architecture

```
Encoder: Input(64,64,3)
  → Conv2D(32, stride=2) + BN + ReLU   →  32×32
  → Conv2D(64, stride=2) + BN + ReLU   →  16×16
  → Conv2D(128, stride=2) + BN + ReLU  →   8×8
  → Flatten → Dense(256) → Dense(2)     →   z ∈ R²

Decoder: z ∈ R²
  → Dense(8×8×128) → Reshape(8,8,128)
  → Conv2DTranspose(64, stride=2)  →  16×16
  → Conv2DTranspose(32, stride=2)  →  32×32
  → Conv2DTranspose(3,  stride=2)  →  64×64 (Sigmoid)
```

| Model | Bottleneck | Loss | Params |
|-------|-----------|------|--------|
| AE | z = Encoder(x) | MSE | 2,458,245 |
| VAE | z = μ + ε·σ, ε~N(0,I) | MSE + KL | 2,458,759 |

---

## Key Results

### Reconstruction MSE (lower = better)

| Region | AE MSE | VAE MSE | VAE Improvement |
|--------|--------|---------|-----------------|
| AbdomenCT | 0.01377 | 0.00513 | **2.69×** |
| BreastMRI | 0.09029 | 0.01864 | **4.85×** |
| CXR | 0.17939 | 0.02414 | **7.43×** |
| ChestCT | 0.00384 | 0.00347 | 1.11× |
| Hand | 0.14957 | 0.02300 | **6.50×** |
| HeadCT | 0.21739 | 0.02275 | **9.56×** |

### Key Findings

- **VAE wins on 5/6 regions** for reconstruction MSE
- **AE overfits** on complex regions (early stopping on CXR, Hand, HeadCT)
- **VAE latent space** is compact and Gaussian (±15 units) vs AE's unstructured wide ranges (up to ±21,000)
- **VAE denoises better** across all complex regions; AE collapses on CXR
- **Only VAE can generate** new images — AE latent space has no valid prior

---

## How to Run

### 1. Prerequisites

```bash
pip install -r requirements.txt
```

### 2. Kaggle API setup

- Download your `kaggle.json` from [kaggle.com/settings](https://www.kaggle.com/settings) → API → Create New Token
- Place it at `~/.kaggle/kaggle.json` (Linux/Mac) or upload when prompted in Colab

### 3. Run the notebook

Open `DSAI490 Assignment 1 AE VAE.ipynb` in:
- **Google Colab** (recommended — enable T4 GPU for ~15 min runtime)
- **Jupyter Lab/Notebook** (requires local GPU for reasonable speed)

Enable GPU: `Runtime → Change runtime type → T4 GPU`

Then: `Runtime → Run all`

---

## Project Structure

```
assig1_490/
├── DSAI490 Assignment 1 AE VAE.ipynb   # Main notebook
├── VIDEO_SCRIPT.md                      # Narrated video script
├── DSAI490_Report.docx                  # Full analysis report
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Git ignore rules
└── README.md                            # This file
```

---

## Concepts Covered

**Reparameterisation Trick**  
Instead of sampling `z ~ N(μ, σ²)` directly (non-differentiable), the VAE writes `z = μ + ε·σ` where `ε ~ N(0,I)`. This moves the randomness into `ε` (no learnable parameters), allowing gradients to flow through `μ` and `log σ²` to the encoder.

**KL Divergence Role**  
`KL(q(z|x) ‖ N(0,I))` penalises the posterior for deviating from the standard normal prior. This forces the latent space to be **dense** and **continuous**, enabling smooth interpolation and unconditional generation.

**ELBO (Evidence Lower Bound)**  
The VAE maximises `ELBO = E[log p(x|z)] - KL(q(z|x) ‖ p(z))`, which is equivalent to minimising `MSE + β·KL`. The reconstruction term and KL term trade off against each other.

---

## Environment

| Component | Version |
|-----------|---------|
| TensorFlow | 2.19.0 |
| GPU | T4 (Google Colab) |
| Precision | mixed_float16 |
| Python | 3.x |

---

*DSAI 490 · April 2026*
# dsai_490_assig_1
