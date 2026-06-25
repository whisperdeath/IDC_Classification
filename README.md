# 🔬 Histopathological Classification of Breast Cancer

**Classical Machine Learning vs Deep Learning for Invasive Ductal Carcinoma (IDC) detection**

A comparative study that classifies breast tissue patches (50×50 px) as cancerous (IDC positive) or healthy (IDC negative), evaluating two paradigms on the same task: hand-crafted texture features with classical classifiers, versus a pre-trained convolutional neural network.

> End-of-studies project — Master in Artificial Intelligence
> Faculté des Sciences Ben M'Sick, Université Hassan II de Casablanca

---

## 📋 Overview

Breast cancer is the most common cancer among women worldwide, and invasive ductal carcinoma (IDC) accounts for the majority of cases. Diagnosis relies on the manual examination of histopathology slides — a process that is time-consuming and subject to variability. This project explores automated patch-level classification as an aid to that process, and compares **how** the classification is best achieved.

The study evaluates two pipelines along three axes: **performance**, **complexity**, and **interpretability**.

| Pipeline | Approach | Features |
|----------|----------|----------|
| **A — Classical ML** | Random Forest & SVM | Hand-crafted texture descriptors (LBP + Haralick) |
| **B — Deep Learning** | MobileNetV2 (transfer learning) | Features learned automatically from pixels |

---

## 📊 Dataset

- **Source:** Breast Histopathology Images (Cruz-Roa et al., 2014) — Kaggle
- **Full dataset:** 277,524 patches of 50×50 px (RGB) from 162 patients
- **Subset used:** 55 patients / ~54,717 patches (for compute tractability)
- **Balanced sample:** 8,000 patches (4,000 IDC- / 4,000 IDC+)
- **Labels:** encoded by folder structure — `<patient_id>/<0 or 1>/<patch>.png`

**Key preparation steps:**
- **Class balancing** by subsampling, so accuracy is meaningful despite the ~72/28 imbalance
- **Patient-wise split** (not patch-wise) to prevent data leakage from near-identical patches of the same slide

---

## 🧪 Methodology

### Pipeline A — Classical Machine Learning
1. Convert each patch to grayscale
2. Extract texture features: **LBP** (26 values) + **Haralick** (13 values) → 39-feature vector
3. Standardize features (`StandardScaler`)
4. Train **Random Forest** and **SVM (RBF)**

### Pipeline B — Deep Learning
1. Resize patches to 96×96, apply MobileNetV2 preprocessing
2. **MobileNetV2** (pre-trained on ImageNet) as a feature extractor + classification head
3. Two-phase training: frozen base, then **fine-tuning** of top layers
4. Data augmentation + early stopping

Both pipelines are evaluated on the **same test set** with the **same metrics** for a fair comparison.

---

## 📈 Results

| Model | Accuracy | Precision (IDC+) | Recall (IDC+) | F1 (IDC+) | AUC |
|-------|:--------:|:----------------:|:-------------:|:---------:|:---:|
| Random Forest | 0.780 | 0.896 | 0.693 | 0.782 | 0.874 |
| SVM (RBF) | 0.782 | 0.890 | 0.702 | 0.785 | 0.873 |
| **MobileNetV2** | **0.839** | **0.909** | **0.796** | **0.849** | **0.922** |

**Key findings:**
- All three models reach near-identical **precision** — the difference is in **recall**.
- MobileNetV2 caught **51 cancers** that *both* classical models missed (false negatives the deep model rescued).
- The advantage of deep learning is concentrated where it matters most clinically: **sensitivity to cancer**.
- Trade-off: the CNN needs a GPU and is a black box, while the classical pipeline is lightweight and interpretable (Random Forest feature importance shows Haralick descriptors dominate).
- **Grad-CAM** confirms MobileNetV2 focuses on dense, nucleus-rich regions — consistent with IDC morphology.

---

## 🚀 Live Demo

An interactive web app lets you test all three models on sample tissue patches:

**🔗 [Try the live demo](https://huggingface.co/spaces/YOUR_USERNAME/idc-detector)**

> Replace the link above with your actual Hugging Face Space URL.

---

## 📁 Repository structure

```
.
├── notebook/
│   └── IDC_classification.ipynb     # Full pipeline (both approaches)
├── app/
│   ├── app.py                       # Gradio demo application
│   ├── requirements.txt
│   ├── models/                      # Trained models (not tracked — see below)
│   └── samples/                     # Sample patches for the demo
├── report/
│   └── Rapport_IDC.docx             # Full project report (French)
├── figures/                         # Generated figures
└── README.md
```

> **Note:** trained model files (`.keras`, `.joblib`) are large and typically excluded from Git. Save them to cloud storage (e.g. Google Drive) or use [Git LFS](https://git-lfs.com/) if you want to track them.

---

## ⚙️ Setup

### Run the notebook (Google Colab recommended)
1. Open `notebook/IDC_classification.ipynb` in Google Colab
2. Set the runtime to **GPU** (`Runtime → Change runtime type → T4 GPU`)
3. Mount Google Drive and set `DATA_DIR` to your dataset path
4. Run all cells

### Run the demo locally
```bash
cd app
pip install -r requirements.txt
python app.py
```

---

## 🛠️ Tech stack

- **ML/DL:** TensorFlow / Keras, scikit-learn, mahotas, OpenCV, scikit-image
- **Demo:** Gradio (deployed on Hugging Face Spaces)
- **Environment:** Google Colab, Google Drive

---

## 👥 Authors

- **Aya Adadi**
- **Marwa Bouzaouit**

**Supervisor:** Pr. EL HABIB Ben Lahmar
**Co-supervisor:** Dr. Oussama Kaich

Master in Artificial Intelligence — FSBM, Université Hassan II de Casablanca · 2025–2026

---

## ⚠️ Disclaimer

This project is for educational and research purposes only. It is **not** a validated medical device and must not be used for clinical diagnosis.

---

## 🙏 Acknowledgements

- Dataset: Cruz-Roa et al., *Automatic detection of invasive ductal carcinoma in whole slide images with convolutional neural networks* (SPIE Medical Imaging, 2014)
- MobileNetV2: Sandler et al. (CVPR, 2018)
