"""Evaluation entry point.

Loads a trained checkpoint, evaluates it on the held-out test split, prints a
``scikit-learn`` classification report and saves a confusion-matrix figure.

Examples
--------
Evaluate the saved Transformer checkpoint::

    python evaluate.py --model transformer
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

from config import Config, DEFAULT_CONFIG
from data import build_classification_datasets, build_ner_datasets, DatasetBundle
from models import TransformerEncoderBlock


CUSTOM_OBJECTS = {"TransformerEncoderBlock": TransformerEncoderBlock}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument(
        "--model",
        choices=DEFAULT_CONFIG.model_choices,
        default="bilstm",
    )
    parser.add_argument(
        "--task",
        choices=("classification", "ner"),
        default=DEFAULT_CONFIG.task,
    )
    return parser.parse_args()


def get_datasets(cfg: Config) -> DatasetBundle:
    """Build datasets for the configured task."""
    if cfg.task == "ner":
        return build_ner_datasets(cfg)
    return build_classification_datasets(cfg)


def collect_predictions(model: tf.keras.Model, test_ds: tf.data.Dataset, cfg: Config):
    """Return ``(y_true, y_pred)`` flat integer arrays from the test set."""
    y_true, y_pred = [], []
    for batch_x, batch_y in test_ds:
        probs = model.predict(batch_x, verbose=0)
        if cfg.task == "ner":
            preds = np.argmax(probs, axis=-1).reshape(-1)
            y_pred.extend(preds.tolist())
            y_true.extend(np.asarray(batch_y).reshape(-1).tolist())
        elif cfg.num_classes == 2:
            preds = (probs.reshape(-1) >= 0.5).astype(int)
            y_pred.extend(preds.tolist())
            y_true.extend(np.asarray(batch_y).reshape(-1).astype(int).tolist())
        else:
            preds = np.argmax(probs, axis=-1)
            y_pred.extend(preds.tolist())
            y_true.extend(np.asarray(batch_y).astype(int).tolist())
    return np.asarray(y_true), np.asarray(y_pred)


def save_confusion_matrix(y_true, y_pred, model_name: str, cfg: Config) -> Path:
    """Plot and save a confusion matrix heatmap; return the file path."""
    cfg.ensure_dirs()
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix - {model_name}")
    out_path = Path(cfg.artifacts_dir) / f"{model_name}_confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    """Load a checkpoint and report evaluation metrics."""
    args = parse_args()
    cfg = replace(DEFAULT_CONFIG, task=args.task)

    ckpt_path = Path(cfg.checkpoints_dir) / f"{args.model}.keras"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {ckpt_path}. Train the model first with "
            f"`python train.py --model {args.model}`."
        )

    print(f"[eval] Loading checkpoint {ckpt_path} ...")
    model = tf.keras.models.load_model(ckpt_path, custom_objects=CUSTOM_OBJECTS)

    bundle = get_datasets(cfg)
    print("[eval] Running test-set evaluation ...")
    test_metrics = model.evaluate(bundle.test, verbose=0, return_dict=True)
    print(f"[eval] Test metrics: {test_metrics}")

    y_true, y_pred = collect_predictions(model, bundle.test, cfg)
    print(f"[eval] Test accuracy (sklearn): {accuracy_score(y_true, y_pred):.4f}\n")
    print(classification_report(y_true, y_pred, digits=4))

    cm_path = save_confusion_matrix(y_true, y_pred, args.model, cfg)
    print(f"[eval] Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    main()
