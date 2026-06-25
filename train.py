"""Training entry point.

Trains one of the available architectures (``bilstm``, ``gru`` or
``transformer``) on the configured task with EarlyStopping, ModelCheckpoint
and TensorBoard callbacks.

Examples
--------
Train a BiLSTM for 5 epochs::

    python train.py --model bilstm --epochs 5

Train the Transformer with a larger batch size::

    python train.py --model transformer --batch-size 128
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import tensorflow as tf

from config import Config, DEFAULT_CONFIG
from data import build_classification_datasets, build_ner_datasets, DatasetBundle
from models import build_model


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a sequence model.")
    parser.add_argument(
        "--model",
        choices=DEFAULT_CONFIG.model_choices,
        default="bilstm",
        help="Architecture to train.",
    )
    parser.add_argument(
        "--task",
        choices=("classification", "ner"),
        default=DEFAULT_CONFIG.task,
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG.epochs)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG.batch_size)
    parser.add_argument(
        "--learning-rate", type=float, default=DEFAULT_CONFIG.learning_rate
    )
    return parser.parse_args()


def make_callbacks(cfg: Config, model_name: str) -> list:
    """Build the standard callback stack for a run."""
    cfg.ensure_dirs()
    ckpt_path = Path(cfg.checkpoints_dir) / f"{model_name}.keras"
    log_dir = Path(cfg.logs_dir) / model_name

    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=1,
        ),
    ]


def compile_model(model: tf.keras.Model, cfg: Config) -> tf.keras.Model:
    """Compile a model with task-appropriate loss and metrics."""
    if cfg.task == "ner":
        loss = "sparse_categorical_crossentropy"
        metrics = ["accuracy"]
    elif cfg.num_classes == 2:
        loss = "binary_crossentropy"
        metrics = ["accuracy"]
    else:
        loss = "sparse_categorical_crossentropy"
        metrics = ["accuracy"]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(cfg.learning_rate),
        loss=loss,
        metrics=metrics,
    )
    return model


def get_datasets(cfg: Config) -> DatasetBundle:
    """Build datasets for the configured task."""
    if cfg.task == "ner":
        return build_ner_datasets(cfg)
    return build_classification_datasets(cfg)


def main() -> None:
    """Run a single training experiment from the command line."""
    args = parse_args()
    cfg = replace(
        DEFAULT_CONFIG,
        task=args.task,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )

    print(f"[train] Building datasets for task='{cfg.task}' ...")
    bundle = get_datasets(cfg)
    print(
        f"[train] vocab_size={bundle.vocab_size} "
        f"train={bundle.train_size} val={bundle.val_size} test={bundle.test_size}"
    )

    print(f"[train] Building model '{args.model}' ...")
    model = build_model(args.model, vocab_size=bundle.vocab_size, cfg=cfg)
    model = compile_model(model, cfg)
    model.summary()

    callbacks = make_callbacks(cfg, args.model)

    start = time.time()
    history = model.fit(
        bundle.train,
        validation_data=bundle.val,
        epochs=cfg.epochs,
        callbacks=callbacks,
    )
    elapsed = time.time() - start

    # Persist run metadata alongside artifacts for the analysis notebook.
    cfg.ensure_dirs()
    meta = {
        "model": args.model,
        "task": cfg.task,
        "train_time_sec": round(elapsed, 1),
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "config": cfg.as_dict(),
    }
    meta_path = Path(cfg.artifacts_dir) / f"{args.model}_history.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[train] Saved run metadata to {meta_path}")


if __name__ == "__main__":
    main()
