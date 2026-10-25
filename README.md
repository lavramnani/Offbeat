<div align="center">
  <img src="watermarked_img_16326576900014688512.jpg" alt="Offbeat Logo" width="500" />

  # Offbeat: Multi-Label ECG Diagnosis with a CNN–Transformer
  
  **University of Toronto Mississauga • CSC413 Fall 2026**

  [![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](#)
  [![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c?logo=pytorch&logoColor=white)](#)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](#)
</div>

## 📖 Overview
**Offbeat** is a multi-label sequence classifier designed to map a 12-lead Electrocardiogram (ECG) to five diagnostic superclasses. By combining the local feature extraction capabilities of a 1D-CNN with the global context awareness of a Transformer encoder, this project aims to provide accurate, multi-label cardiac diagnostics.

### 👥 Team Members
- **Sahaj** (GitHub: [@sahaj](https://github.com/sahajmalavia) - Data Pipeline & Augmentation
- **Alex** (GitHub: [@alexvoidoc](https://github.com/alexvoidoc)) - Evaluation & Metrics
- **Lav** (GitHub: [@lavramnani](https://github.com/lavramnani)) - Model Architecture & Training 
- **Esha** (GitHub: [@esha](https://github.com/rainyalgorithms)) ) - Experiments, Ablations, & Ethics

---

## 🎯 The Task
A single ECG recording can present multiple underlying conditions. Our model ingests a sequence $x_1, \dots, x_T$ of 12-dimensional voltage vectors sampled at 100 Hz ($T = 1,000$ for a 10s recording) and outputs 5 independent probabilities for:
1. **Normal (NORM)**
2. **Myocardial Infarction (MI)**
3. **ST/T Change (STTC)**
4. **Conduction Disturbance (CD)**
5. **Hypertrophy (HYP)**

Since these conditions are not mutually exclusive, each class utilizes its own sigmoid activation and binary cross-entropy loss.

---

## 🧠 Model Architecture
Our architecture utilizes a **1D-CNN front-end** feeding into a **Transformer encoder** (~939K parameters), trained from scratch in PyTorch. 

1. **CNN Front-End:** Three `Conv1d` blocks (kernels 7/5/5, stride 2, 64/128/128 channels, BatchNorm + ReLU) to process the signal and output $T/8$ tokens. Each token sees 0.31s of the signal (covering a typical QRS complex).
2. **Tokenization:** A learned `[CLS]` token is prepended, and learned positional embeddings are added.
3. **Transformer Encoder:** 4 layers (4 heads, width 128, feed-forward 512, dropout 0.1) utilizing self-attention to link heartbeats across the entire recording.
4. **Classification Head:** The `[CLS]` output passes through LayerNorm and a Linear layer (128 → 5) followed by a sigmoid activation.

**Baselines for Comparison:**
- Class prevalence
- Logistic regression on hand-crafted features
- CNN alone
- CNN + BiLSTM

---

## 📊 Dataset
We use the **PTB-XL v1.0.3 dataset** [1], containing 21,799 ten-second 12-lead ECGs from 18,869 patients, annotated by cardiologists. 
- **Splits:** 17,084 (Train) / 2,146 (Validation) / 2,158 (Test)
- **Imbalance & Multi-label nature:** 24.1% of records contain two or more classes. Hypertrophy (HYP) is 3.6x rarer than Normal (NORM). 
- **Metrics:** Due to heavy class imbalance, we evaluate using **macro-AUROC**. 

---

## ⚖️ Ethical Implications
Medical machine learning models carry significant weight. Errors fall unevenly across different demographics:
- **Demographic Disparities:** We report AUROC separated by age band and sex, as ECG criteria fundamentally differ by sex, and median ages vary between our diagnostic classes (54 for NORM vs. 67 for disease classes).
- **False Negatives vs. False Positives:** A missed MI delays urgent care, while false alarms cause anxiety. We explicitly tune our thresholds on validation data to address this trade-off.
- **Generalizability:** Because the training data is sourced from Germany (1984–2001) and severely lacks pediatric representation (0.6%), we conduct external testing on the Chapman-Shaoxing dataset (China) to measure out-of-distribution performance.

---

## 🚀 Setup & Installation
```bash
# Clone the repository
git clone [https://github.com/lavramnani/Offbeat.git](https://github.com/lavramnani/Offbeat.git)
cd Offbeat

# Create a virtual environment and install dependencies
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
pip install -r requirements.txt
