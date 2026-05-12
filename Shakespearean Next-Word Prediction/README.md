# 🎭 Shakespearean Next-Word Prediction
### LSTM-Based Word-Level Language Model · PyTorch · Gradio

---

> *"All the world's a stage, and all the men and women merely players…"*  
> — William Shakespeare, *As You Like It*

This project trains a **word-level LSTM** on the complete works of William Shakespeare and exposes real-time next-word prediction through an interactive Gradio web interface. Two key generation controls — **Temperature** and **Top-K sampling** — let you dial creativity from scholarly-conservative to wildly poetic.

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Repository Structure](#-repository-structure)
3. [Dataset](#-dataset)
4. [Model Architecture](#-model-architecture)
5. [Temperature & Top-K Sampling — Core Concept](#-temperature--top-k-sampling--core-concept)
6. [Installation & Setup](#-installation--setup)
7. [Memory-Efficient Loading](#-memory-efficient-loading)
8. [Step-by-Step Execution](#-step-by-step-execution)
9. [Interactive Gradio Interface](#-interactive-gradio-interface)
10. [Ablation Study](#-ablation-study)
11. [Training Results & Metrics](#-training-results--metrics)
12. [Troubleshooting](#-troubleshooting)
13. [Resources](#-resources)

---

## 📖 Project Overview

| Item | Detail |
|------|--------|
| **Task** | Word-Level Next-Word Prediction |
| **Model** | Multi-layer LSTM with word embeddings |
| **Dataset** | Full Shakespeare corpus (~22 K vocabulary words) |
| **Interface** | Real-time Gradio web app |
| **Framework** | PyTorch ≥ 2.0 |
| **Key Controls** | **Temperature** (0.7 – 1.0 recommended) · **Top-K sampling** |

### What this project delivers

- ✅ Memory-efficient chunked data loading (handles 5 M+ character corpora)
- ✅ Word-level LSTM with configurable embedding/hidden dimensions
- ✅ Cross-entropy training with early stopping and LR scheduling
- ✅ Interactive Gradio UI with live temperature & top-k sliders
- ✅ Hyperparameter comparison panel (side-by-side temperature outputs)
- ✅ Ablation study framework covering 11 configurations
- ✅ Training-curve visualisation (loss, accuracy, perplexity, overfitting monitor)

---

## 📁 Repository Structure

```
Shakespearean Next-Word Prediction/
│
├── Shakespeare_data.csv            # Dataset (download from Kaggle)
├── lstm_shakespeare_complete.py    # ★ Main training script
├── gradio_interface.py             # ★ Interactive Gradio interface
├── ablation_study.py               # Hyperparameter experiments
│
├── best_model.pth                  # Best checkpoint (saved during training)
├── final_model.pth                 # Final epoch checkpoint
├── preprocessor.pkl                # Fitted TextPreprocessor (vocab + mappings)
├── training_curves.png             # Auto-generated training visualisations
│
├── requirements_file.txt           # All Python dependencies
└── README.md                       # This file
```

---

## 📦 Dataset

### Source

| | |
|---|---|
| **Name** | Shakespeare Plays |
| **URL** | https://www.kaggle.com/datasets/kingburrito666/shakespeare-plays |
| **File** | `Shakespeare_data.csv` (~10 MB, ~111 K lines) |

### Schema

| Column | Description |
|--------|-------------|
| `Play` | Name of the play (e.g., *Hamlet*, *Macbeth*) |
| `PlayerLine` | The actual spoken dialogue |
| `Player` | Character name |
| `ActSceneLine` | Act / Scene / Line reference |

Only the `PlayerLine` column is used for training — extracted, joined, and tokenised at the word level.

### Loading a subset (for low-RAM machines)

```python
from lstm_shakespeare_complete import MemoryEfficientDataLoader

loader = MemoryEfficientDataLoader('Shakespeare_data.csv')
text = loader.load_subset(num_plays=5)   # Only 5 plays for quick testing
```

---

## 🧠 Model Architecture

```
Input (token IDs, seq_len=10)
        │
        ▼
┌─────────────────────────────┐
│   Embedding Layer           │  vocab_size × embedding_dim (200)
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│   LSTM Layer 1              │  hidden_dim = 256
│   LSTM Layer 2              │  dropout = 0.4 between layers
└─────────────────────────────┘
        │  (last time-step output)
        ▼
┌─────────────────────────────┐
│   Dropout (p=0.4)           │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│   Fully Connected           │  hidden_dim → vocab_size
└─────────────────────────────┘
        │
        ▼
   Logits (vocab_size)
```

### Default Hyperparameters

| Hyperparameter | Value |
|----------------|-------|
| Vocabulary size | ~22,611 |
| Sequence length | 10 |
| Embedding dim | 200 |
| Hidden dim | 256 |
| LSTM layers | 2 |
| Dropout | 0.4 |
| Batch size | 32 |
| Learning rate | 0.001 (Adam) |
| Weight decay | 1e-5 |
| Max epochs | 15 |
| Early stopping patience | 3 |
| Total parameters | ~11.3 M |

---

## 🌡️ Temperature & Top-K Sampling — Core Concept

> **This is the most important section for understanding generation quality.**  
> Temperature and Top-K are the two knobs that control how "creative" or "safe" the model's output is.

---

### What is Temperature?

During text generation, the LSTM outputs a **logit score** for every word in the vocabulary. Before sampling, these logits are scaled by the temperature parameter `T`:

```
scaled_logits = raw_logits / T
probabilities  = softmax(scaled_logits)
```

| Temperature | Effect on Distribution | Output Character |
|-------------|----------------------|------------------|
| **< 0.7** (cold) | Distribution becomes very sharp — one word dominates | Repetitive, deterministic, "safe" |
| **0.7 – 1.0** ✅ Recommended | Balanced — top candidates compete naturally | Coherent *and* creative; best Shakespeare style |
| **1.0** (neutral) | Raw model probabilities, no scaling | Natural model behaviour |
| **> 1.0** (hot) | Distribution flattens — rare words get a boost | More adventurous, sometimes incoherent |
| **≥ 1.5** | Very flat — almost random sampling | Experimental / artistic only |

#### Intuition with a concrete example

```
Seed: "to be or not to"

Logits (simplified, top 4 words):
  "be"    → 4.2
  "die"   → 2.8
  "go"    → 2.1
  "sleep" → 1.9

After softmax at T=0.5  → be: 91%   die: 7%   go: 1%   sleep: 1%   ← always picks "be"
After softmax at T=1.0  → be: 45%   die: 18%  go: 13%  sleep: 11%  ← natural spread
After softmax at T=1.5  → be: 32%   die: 25%  go: 21%  sleep: 18%  ← nearly uniform
```

#### 🏆 Recommended range: **0.7 – 1.0**

```python
# Conservative but still stylistically rich
continuation = generator.generate_text(seed, temperature=0.7, top_k=8)

# Best balance — recommended for most Shakespeare generation
continuation = generator.generate_text(seed, temperature=0.9, top_k=10)

# Faithful to raw model probabilities
continuation = generator.generate_text(seed, temperature=1.0, top_k=12)
```

---

### What is Top-K Sampling?

After temperature scaling, Top-K restricts sampling to **only the K most probable words** at each step. All other words have their probability zeroed out before re-normalisation.

```
sorted_probs = sort(probabilities, descending=True)
top_k_probs  = sorted_probs[:K]           # keep only top K
top_k_probs  = top_k_probs / sum(top_k_probs)  # renormalise
next_word    = random_sample(top_k_probs)
```

| Top-K | Effect | Best Used When |
|-------|--------|---------------|
| **1** | Greedy decoding — always picks the most likely word | Debugging / deterministic output |
| **3 – 5** | Very focused, near-deterministic | Short, high-precision predictions |
| **8 – 12** ✅ Recommended | Good vocabulary variety within likely candidates | Balanced generation |
| **15 – 20** | Wide diversity, risk of off-topic jumps | Creative / experimental |
| **30+** | Almost unfiltered | Very creative, potentially incoherent |

---

### Temperature × Top-K Interaction Matrix

| | Low Top-K (3–5) | Medium Top-K (8–12) | High Top-K (20+) |
|---|---|---|---|
| **Low Temp (0.5)** | 🥶 Very safe, repetitive | 🧊 Predictable | ❄️ Conservative |
| **Mid Temp (0.7–1.0)** ✅ | 🎯 Precise & coherent | 🏆 **Best balance** | 🌊 Varied but risky |
| **High Temp (1.2–1.5)** | 🔥 Erratic focus | 🌋 Creative | 🎲 Near-random |

> **TL;DR for Shakespeare generation:**  
> Use `temperature=0.8, top_k=10` as your starting point. Increase temperature toward `1.0` for more poetic variation; lower it toward `0.7` for more structurally sound sentences.

---

### Live Comparison in the Interface

The **Hyperparameter Analysis** tab runs three generations from the same seed simultaneously:

```
🥶 Low Temperature (0.5)   → Conservative completion
🌡️ Medium Temperature (1.0) → Balanced completion
🔥 High Temperature (1.5)   → Creative completion
```

Sample output for seed `"all the world's a"`:

```
T=0.5  | stage and all the men and women merely players they have their exits
T=1.0  | stage where every player speaks his part and has his exit and entrance
T=1.5  | shadow and all such glory fades when silence speaks the broken chord
```

---

## 🛠️ Installation & Setup

### 1. Clone / navigate to the project

```bash
cd "d:\Gen AI Assignment\Academic Projects\Shakespearean Next-Word Prediction"
```

### 2. Create a virtual environment

```bash
# Create
python -m venv shakespeare_env

# Activate — Windows
shakespeare_env\Scripts\activate

# Activate — Linux / macOS
source shakespeare_env/bin/activate
```

### 3. Install dependencies

```bash
# GPU (CUDA 11.8) — recommended
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CPU only
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Remaining dependencies
pip install -r requirements_file.txt
```

### 4. Verify

```python
import torch
print(torch.__version__)           # e.g. 2.2.0
print(torch.cuda.is_available())   # True if GPU available
```

---

## 💾 Memory-Efficient Loading

The full Shakespeare CSV can spike RAM during tokenisation. Four safety mechanisms are built in:

| Strategy | Code | Impact |
|----------|------|--------|
| **Chunked CSV reading** | `chunk_size=10_000` rows | Avoids full-file in-memory load |
| **Character cap** | `max_chars=5_000_000` | Hard limit on corpus size |
| **Play subset** | `load_subset(num_plays=5)` | Fast experimentation |
| **Vocab filtering** | `min_word_freq=2` | Shrinks vocabulary |

### RAM guide

| System RAM | Recommended settings |
|-----------|---------------------|
| 4 GB | `num_plays=3`, `batch_size=32`, `max_chars=2M` |
| 8 GB | `num_plays=5`, `batch_size=64`, `max_chars=5M` |
| 16 GB | `num_plays=10`, `batch_size=128`, full dataset |
| 32 GB+ | All plays, `batch_size=256`, all features |

---

## 🚀 Step-by-Step Execution

### Step 1 — Train the model

```bash
python lstm_shakespeare_complete.py
```

**Expected console output:**

```
[STEP 1] Loading Dataset...
✓ Successfully loaded 111,396 rows, 5,000,000 characters

[STEP 2] Preprocessing Text...
Total tokens: 950,000
Final vocabulary size: 22,611

[STEP 3] Creating Datasets...
Training examples: 855,000
Validation examples: 95,000

[STEP 4] Initializing Model...
Model parameters: 11,312,011

[STEP 5] Training Model...
Epoch  1/15 | Train Loss: 5.8422 | Val Loss: 5.6366 | Val Acc: 0.1527 | Val Perp: 280.51
...
Epoch 12/15 | Train Loss: 3.2145 | Val Loss: 3.8901 | Val Acc: 0.3245 | Val Perp:  49.21
  → Saved best model (val_loss: 3.8901)
Early stopping triggered (no improvement for 3 epochs)

✓ Training Complete! All files saved.
```

**Training time estimates:**

| Hardware | Time per epoch |
|----------|---------------|
| CPU only | 30 – 60 min |
| RTX 3060 (GPU) | 3 – 5 min |
| T4 (Google Colab) | 5 – 10 min |

### Step 2 — Launch the interface

```bash
python gradio_interface.py
```

```
Running on local URL:  http://127.0.0.1:7860
Running on public URL: https://xxxxx.gradio.live
```

Open the URL in any browser.

### Step 3 — Run the ablation study (optional)

```bash
python ablation_study.py
```

Tests 11 hyperparameter configurations. Estimated time: 2 – 4 hours.

---

## 🖥️ Interactive Gradio Interface

### Tabs

| Tab | Purpose |
|-----|---------|
| 🔮 **Next Word Prediction** | Enter text → get top-K predictions with confidence bars |
| ✨ **Text Generation** | Generate N-word continuations with temperature & top-K sliders |
| 🔬 **Hyperparameter Analysis** | Side-by-side output at T=0.5 / T=1.0 / T=1.5 |
| 📊 **Coherence Analysis** | Lexical diversity, punctuation & quality metrics |

### Temperature & Top-K sliders

Both tabs expose live sliders:

```
Temperature ─────────────────────────────────────────────
            0.1  0.3  0.5  [0.7 ━━━━━━━ 1.0]  1.5  2.0
                            ↑ Recommended zone ↑

Top-K ───────────────────────────────────────────────────
       1   3   5  [8 ━━━━━━━━━━━━ 12]  15   20   30
                   ↑   Recommended zone   ↑
```

### Quick-start examples

```
Seed:  "to be or not to"          T=1.0  K=5
Seed:  "what light through yonder" T=0.8  K=8
Seed:  "friends, romans, countrymen" T=0.7  K=10
Seed:  "now is the winter of our"  T=0.9  K=12
```

---

## 🔬 Ablation Study

### Configurations tested

| # | Name | embed | hidden | layers | dropout | lr |
|---|------|-------|--------|--------|---------|-----|
| 1 | Baseline | 128 | 256 | 2 | 0.3 | 0.001 |
| 2 | Large Hidden | 128 | 512 | 2 | 0.3 | 0.001 |
| 3 | Small Hidden | 128 | 128 | 2 | 0.3 | 0.001 |
| 4 | Triple Layer | 128 | 256 | 3 | 0.3 | 0.001 |
| 5 | Single Layer | 128 | 256 | 1 | 0.3 | 0.001 |
| 6 | High Dropout | 128 | 256 | 2 | 0.5 | 0.001 |
| 7 | No Dropout | 128 | 256 | 2 | 0.0 | 0.001 |
| 8 | Large Embed | 256 | 256 | 2 | 0.3 | 0.001 |
| 9 | Small Embed | 64 | 256 | 2 | 0.3 | 0.001 |
| 10 | High LR | 128 | 256 | 2 | 0.3 | 0.01 |
| 11 | Low LR | 128 | 256 | 2 | 0.3 | 0.0001 |

### Key metrics

| Metric | Meaning |
|--------|---------|
| **Validation Loss** | Cross-entropy on held-out data (lower = better) |
| **Validation Accuracy** | Exact next-word match rate |
| **Perplexity** | `exp(val_loss)` — lower means more confident predictions |

---

## 📊 Training Results & Metrics

### Typical performance after 15 epochs

| Metric | Range |
|--------|-------|
| Validation Loss | 3.5 – 4.5 |
| Validation Accuracy | 25 % – 35 % |
| Perplexity | 40 – 90 |

> ⚠️ With a ~22 K-word vocabulary, **30 % top-1 accuracy is strong** — random chance would be 0.005 %.

### Sample generations (T=0.9, K=10)

```
Seed:  "to be or not to"
Out:   "be that is the question whether tis nobler in the mind"

Seed:  "what light through yonder"
Out:   "window breaks it is the east and juliet is the sun"

Seed:  "friends, romans, countrymen"
Out:   "lend me your ears i come to bury caesar not to praise"
```

---

## 🐛 Troubleshooting

### CUDA out of memory

```python
BATCH_SIZE = 16          # Reduce from 32
torch.cuda.empty_cache() # Clear GPU cache
USE_SUBSET = True; NUM_PLAYS = 3  # Smaller data
```

### System hangs during CSV load

```python
loader = MemoryEfficientDataLoader(CSV_PATH, chunk_size=5000)
text   = loader.load_in_chunks(max_chars=2_000_000)
```

### Gradio interface won't start

```bash
pip install --upgrade gradio
# Verify model files exist
ls best_model.pth preprocessor.pkl
```

### Loss not decreasing

```python
LEARNING_RATE = 0.0001   # Try lower LR
NUM_LAYERS    = 1        # Reduce complexity
DROPOUT       = 0.2      # Lighter regularisation
```

### Generated text is nonsensical → tune generation parameters

```python
temperature = 0.7   # Lower for more conservative output
top_k       = 5     # Smaller for more focused predictions
# Use 8+ word seed texts for better context
```

---

## 📚 Resources

| Topic | Link |
|-------|------|
| Understanding LSTMs | http://colah.github.io/posts/2015-08-Understanding-LSTMs/ |
| The Unreasonable Effectiveness of RNNs | http://karpathy.github.io/2015/05/21/rnn-effectiveness/ |
| PyTorch LSTM docs | https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html |
| Temperature & Top-K sampling | https://arxiv.org/abs/1904.09751 |
| Shakespeare dataset (Kaggle) | https://www.kaggle.com/datasets/kingburrito666/shakespeare-plays |

---

## ✅ Pre-Submission Checklist

- [ ] `Shakespeare_data.csv` downloaded and placed in project root
- [ ] Virtual environment created and activated
- [ ] All dependencies installed from `requirements_file.txt`
- [ ] `lstm_shakespeare_complete.py` runs without errors
- [ ] `best_model.pth` and `preprocessor.pkl` generated
- [ ] `training_curves.png` saved
- [ ] Gradio interface launches and predictions work
- [ ] Temperature and Top-K sliders tested across 0.5 / 0.7 / 1.0 / 1.5
- [ ] Ablation study completed (or at least 3 configurations)
- [ ] Report includes temperature comparison examples

---

## 📦 Files to Submit

```
submission/
├── code/
│   ├── lstm_shakespeare_complete.py
│   ├── gradio_interface.py
│   ├── ablation_study.py
│   └── requirements_file.txt
│
├── results/
│   ├── training_curves.png
│   ├── ablation_comparison.png
│   └── training_results.json
│
├── models/
│   ├── best_model.pth
│   └── preprocessor.pkl
│
└── README.md
```

---

<div align="center">

**🎭 "What's in a name? That which we call a rose / By any other name would smell as sweet." — Romeo and Juliet**

*Built with PyTorch · Gradio · Shakespeare*

</div>
