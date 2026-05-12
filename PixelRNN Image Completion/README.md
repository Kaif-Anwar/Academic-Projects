# PixelRNN Image Completion

A deep learning pipeline for reconstructing occluded images using a **Row-LSTM PixelRNN** architecture, trained on paired occluded/original image datasets and served via an interactive **Streamlit** web interface.

---

## 📌 Overview

This project implements a PixelRNN-inspired model that learns to complete missing or corrupted regions in images. The model processes each image row-by-row using LSTM units, capturing spatial dependencies to generate coherent reconstructions.

Two training variants are included:

| Variant | Description |
|---|---|
| **Row LSTM** | Standard row-wise LSTM processing |
| **Diagonal BiLSTM** | Diagonal scanning for richer context capture |

---

## 🗂️ Project Structure

```
PixelRNN Image Completion/
│
├── models/
│   └── pixelrnn.py          # PixelRNN & RowLSTMBlock architecture
│
├── utils/
│   └── dataset.py           # ImageCompletionDataset with Albumentations augmentations
│
├── checkpoints/
│   └── best.pt              # Saved Row-LSTM model weights
│
├── Diagonal/
│   ├── COLAB_DIAGONAL_PIXELRNN.txt   # Diagonal BiLSTM training notebook (Colab)
│   ├── COLAB_TRAINING_CELL.txt       # Training cell script
│   ├── best (1).pt                   # Best Diagonal model checkpoint
│   ├── diagonal_loss_curve.png
│   ├── diagonal_accuracy_metrics.png
│   └── diagonal_comprehensive_metrics.png
│
├── ROW LSTM/
│   ├── accuracy_metrics.png
│   └── loss_curve (1).png
│
├── app.py                   # Streamlit inference UI
├── requirements.txt
└── README.md
```

---

## 🏗️ Model Architecture

The `PixelRNN` model (`models/pixelrnn.py`) is built from three stages:

1. **Stem** — Two convolutional layers extract local features from the input image.
2. **Row-LSTM Blocks** — A configurable number of `RowLSTMBlock` layers scan each image row left-to-right using a unidirectional LSTM, propagating context across spatial positions.
3. **Head** — Two 1×1 convolutions project features back to a 3-channel RGB output, followed by a Sigmoid activation to produce pixel values in `[0, 1]`.

```
Input (B, 3, H, W)
    └─> Stem (Conv2d × 2 + ReLU)
        └─> RowLSTMBlock × N (row-wise LSTM)
            └─> Head (Conv1×1 × 2 + Sigmoid)
                └─> Output (B, 3, H, W)
```

**Default config:** `in_channels=3`, `base_channels=64`, `num_rows=3`

---

## 📦 Dataset Format

The `ImageCompletionDataset` (`utils/dataset.py`) expects the following folder layout:

```
dataset_root/
└── train/
    ├── occluded_images/
    │   ├── occluded_bed_1.jpg
    │   ├── occluded_bed_2.jpg
    │   └── ...
    └── original_images/
        ├── bed_1.jpg
        ├── bed_2.jpg
        └── ...
```

- **Naming convention:** Each occluded file must be prefixed with `occluded_` relative to its ground-truth pair (e.g., `occluded_bed_1.jpg` ↔ `bed_1.jpg`).
- The dataset auto-splits into **90% train / 10% val** with a fixed random seed.
- Training augmentations include horizontal flips, brightness/contrast jitter, and colour jitter via **Albumentations**.

---

## 🚀 Getting Started

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd "PixelRNN Image Completion"
pip install -r requirements.txt
```

### 2. Train the Model (Google Colab)

Training scripts are provided as plain-text Colab cell exports:

- **Row-LSTM:** `ROW LSTM/` — run cells from the exported training script.
- **Diagonal BiLSTM:** `Diagonal/COLAB_DIAGONAL_PIXELRNN.txt` — open in Colab, paste cells, and run.

After training, save the best checkpoint to `checkpoints/best.pt`.

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 🖥️ Streamlit Interface

The inference UI (`app.py`) provides:

| Feature | Details |
|---|---|
| **Checkpoint selector** | Path input defaulting to `checkpoints/best.pt` |
| **Image size slider** | 32–256 px (default 64) |
| **Occluded image upload** | PNG / JPG / JPEG |
| **Optional original upload** | Side-by-side comparison |
| **3-column view** | Occluded → Reconstructed → Original |

> GPU is used automatically if CUDA is available; falls back to CPU otherwise.

---

## 📊 Results

Training metrics are saved in the respective variant folders:

| Variant | Loss Curve | Accuracy Metrics |
|---|---|---|
| Row LSTM | `ROW LSTM/loss_curve (1).png` | `ROW LSTM/accuracy_metrics.png` |
| Diagonal | `Diagonal/diagonal_loss_curve.png` | `Diagonal/diagonal_accuracy_metrics.png` |

---

## 🔧 Requirements

```
torch
albumentations
streamlit
pillow
torchvision
kagglehub
scikit-image
tqdm
matplotlib
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## 📄 Report

A full project report is available at [`PixelRNN-Image-Completion.pdf`](./PixelRNN-Image-Completion.pdf).

---

## 📝 License

This project was developed as part of a **Generative AI academic assignment**. For academic or educational use only.
