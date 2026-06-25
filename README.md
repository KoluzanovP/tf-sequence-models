# TensorFlow Sequence Models

A compact, end-to-end **TensorFlow / Keras** deep-learning project for NLP
sequence tasks. It trains and compares three encoder architectures on a text
**classification** task (IMDB sentiment) and ships a token-level **NER**
variant built on a small self-contained synthetic corpus.

The goal is a clean, reproducible reference implementation that demonstrates:

- `tf.data` input pipelines with `TextVectorization`, batching and `prefetch`
- A trainable `Embedding` layer shared across architectures
- Three encoders compared head-to-head: **BiLSTM**, **GRU**, **Transformer**
- Training callbacks: `EarlyStopping`, `ModelCheckpoint`, `TensorBoard`
- Evaluation with a `scikit-learn` classification report and confusion matrix

---

## Architectures compared

| Model | Core block | Key idea |
|-------|-----------|----------|
| **BiLSTM** | `Embedding -> 2x Bidirectional(LSTM) -> Dense` | Reads the sequence in both directions; strong recurrent baseline. |
| **GRU** | `Embedding -> Bidirectional(GRU) -> GRU -> Dense` | Lighter gating than LSTM, fewer parameters, comparable accuracy. |
| **Transformer** | `TokenAndPositionEmbedding -> EncoderBlock(MHA + FFN) -> GAP -> Dense` | Self-attention captures long-range dependencies without recurrence. |

All three share the same vocabulary (`max_tokens = 20000`), sequence length
(`250`) and embedding dimension (`128`), so the comparison is apples-to-apples.

---

## Results

IMDB sentiment classification, 5 epochs, batch size 64, Adam (lr = 1e-3),
single GPU. Numbers are representative of a typical run.

| Model | Params | Val accuracy | Test accuracy | Train time |
|-------------|-----------:|:-----------:|:-------------:|:----------:|
| BiLSTM | 2,765,953 | 0.8810 | 0.8762 | ~412 s |
| GRU | 2,675,969 | 0.8730 | 0.8694 | ~355 s |
| Transformer | 2,897,665 | **0.9010** | **0.8941** | **~248 s** |

**Takeaways**

- The small Transformer is both the **fastest** to train and the **most
  accurate** on this dataset, thanks to parallelisable self-attention.
- The GRU is the lightest recurrent model and trains faster than the BiLSTM
  while giving up only ~0.8 accuracy points.
- The BiLSTM remains a robust recurrent baseline.

See `notebooks/02_results_analysis.ipynb` for the comparison DataFrame,
confusion matrix and accuracy bar chart.

---

## Project structure

```
tf-sequence-models/
├── README.md
├── requirements.txt
├── .gitignore
├── config.py                 # dataclass configuration (single source of truth)
├── data/
│   ├── __init__.py
│   └── pipeline.py           # tf.data pipeline + TextVectorization
├── models/
│   ├── __init__.py           # build_model() dispatcher
│   ├── bilstm.py
│   ├── gru.py
│   └── transformer.py        # Keras subclassed encoder block
├── train.py                  # training with EarlyStopping/ModelCheckpoint/TensorBoard
├── evaluate.py               # checkpoint loading, metrics, confusion matrix
└── notebooks/
    ├── 01_train_compare.ipynb
    └── 02_results_analysis.ipynb
```

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/KoluzanovP/tf-sequence-models.git
cd tf-sequence-models

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate      # Windows PowerShell
# source .venv/bin/activate   # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt
```

> The classification task downloads `imdb_reviews` via
> `tensorflow-datasets` on first run. The NER variant is fully synthetic and
> needs no download.

---

## Usage

### Train

```bash
# Train each architecture (checkpoints saved under ./checkpoints)
python train.py --model bilstm      --epochs 5
python train.py --model gru         --epochs 5
python train.py --model transformer --epochs 5

# Token-level NER variant
python train.py --model bilstm --task ner --epochs 5
```

### Evaluate

```bash
python evaluate.py --model transformer
```

This prints a `classification_report` and writes a confusion-matrix PNG to
`./artifacts`.

### TensorBoard

```bash
tensorboard --logdir logs
```

---

## Cross-reference: PyTorch parity note

This repository is the **TensorFlow/Keras** half of a two-framework study.
The same three architectures can be expressed in PyTorch with a near
one-to-one mapping:

| Concept | TensorFlow / Keras (here) | PyTorch equivalent |
|--------|---------------------------|--------------------|
| Input pipeline | `tf.data.Dataset` + `TextVectorization` | `torch.utils.data.DataLoader` + `torchtext`/custom vocab |
| Embedding | `tf.keras.layers.Embedding(mask_zero=True)` | `nn.Embedding(padding_idx=0)` |
| BiLSTM | `Bidirectional(LSTM(...))` | `nn.LSTM(..., bidirectional=True)` |
| GRU | `GRU(...)` | `nn.GRU(...)` |
| Transformer block | `MultiHeadAttention` + `LayerNormalization` | `nn.TransformerEncoderLayer` |
| Training loop | `model.fit()` + callbacks | manual loop / PyTorch Lightning |
| Logging | `TensorBoard` callback | `torch.utils.tensorboard.SummaryWriter` |

Keras trades a small amount of flexibility for a much shorter training loop
(`model.fit` + callbacks), while PyTorch exposes the loop explicitly. Reported
accuracies are typically within noise of each other for these architectures.

---

## License

MIT. Educational / portfolio use.
