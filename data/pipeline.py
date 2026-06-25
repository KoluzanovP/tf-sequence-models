"""tf.data input pipelines for the sequence-modelling experiments.

The module exposes two task-specific builders:

* :func:`build_classification_datasets` - sentence-level sentiment
  classification using the ``imdb_reviews`` dataset from
  ``tensorflow_datasets``.
* :func:`build_ner_datasets` - a token-level Named-Entity-Recognition
  variant built from a tiny in-repo synthetic corpus so the code is fully
  runnable without large downloads.

Both builders share a common ``TextVectorization`` layer created by
:func:`build_vectorizer`, batch with ``tf.data`` and use ``prefetch`` for
input-pipeline overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import tensorflow as tf

try:  # tensorflow_datasets is optional at import time.
    import tensorflow_datasets as tfds
except Exception:  # pragma: no cover - handled gracefully at call time.
    tfds = None

from config import Config, DEFAULT_CONFIG


AUTOTUNE = tf.data.AUTOTUNE


@dataclass
class DatasetBundle:
    """Container returned by the dataset builders.

    Attributes
    ----------
    train, val, test:
        ``tf.data.Dataset`` objects already batched and prefetched.
    vectorizer:
        The adapted ``TextVectorization`` layer (vocabulary is frozen).
    vocab_size:
        Effective vocabulary size including the OOV / padding tokens.
    train_size, val_size, test_size:
        Number of examples in each split (best-effort cardinality).
    """

    train: tf.data.Dataset
    val: tf.data.Dataset
    test: tf.data.Dataset
    vectorizer: tf.keras.layers.TextVectorization
    vocab_size: int
    train_size: int
    val_size: int
    test_size: int


def build_vectorizer(
    text_samples: tf.data.Dataset,
    cfg: Config = DEFAULT_CONFIG,
    split_mode: str = "whitespace",
) -> tf.keras.layers.TextVectorization:
    """Create and adapt a ``TextVectorization`` layer.

    Parameters
    ----------
    text_samples:
        A ``tf.data.Dataset`` of raw strings used to learn the vocabulary.
    cfg:
        Project configuration (provides ``max_tokens`` and ``sequence_length``).
    split_mode:
        ``"whitespace"`` keeps tokens splittable for the NER task; the default
        Keras splitting is used for classification.

    Returns
    -------
    tf.keras.layers.TextVectorization
        An adapted, frozen vectorization layer.
    """
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=cfg.max_tokens,
        output_mode="int",
        output_sequence_length=cfg.sequence_length,
        split=("whitespace" if split_mode == "whitespace" else "standard"),
        standardize="lower_and_strip_punctuation"
        if split_mode != "whitespace"
        else "lower",
    )
    vectorizer.adapt(text_samples)
    return vectorizer


def _split_train_val(
    ds: tf.data.Dataset, val_split: float, total: int
) -> Tuple[tf.data.Dataset, tf.data.Dataset, int, int]:
    """Split an unbatched dataset into train/val by element count."""
    val_count = int(total * val_split)
    val_ds = ds.take(val_count)
    train_ds = ds.skip(val_count)
    return train_ds, val_ds, total - val_count, val_count


def build_classification_datasets(
    cfg: Config = DEFAULT_CONFIG,
) -> DatasetBundle:
    """Build batched train/val/test datasets for text classification.

    Uses ``imdb_reviews`` via ``tensorflow_datasets``. The raw training split
    is partitioned into train/validation according to ``cfg.val_split``.
    """
    if tfds is None:  # pragma: no cover
        raise ImportError(
            "tensorflow_datasets is required for the classification task. "
            "Install it with `pip install tensorflow-datasets`."
        )

    tf.random.set_seed(cfg.seed)

    (raw_train, raw_test), info = tfds.load(
        cfg.dataset_name,
        split=["train", "test"],
        as_supervised=True,
        with_info=True,
    )

    n_train_total = int(info.splits["train"].num_examples)
    n_test = int(info.splits["test"].num_examples)

    raw_train = raw_train.shuffle(cfg.shuffle_buffer, seed=cfg.seed)
    train_raw, val_raw, n_train, n_val = _split_train_val(
        raw_train, cfg.val_split, n_train_total
    )

    # Adapt the vectorizer only on training texts to avoid leakage.
    text_only = train_raw.map(lambda x, y: x, num_parallel_calls=AUTOTUNE)
    vectorizer = build_vectorizer(text_only, cfg, split_mode="standard")
    vocab_size = len(vectorizer.get_vocabulary())

    def vectorize(text, label):
        return vectorizer(text), label

    def finalize(ds: tf.data.Dataset, training: bool) -> tf.data.Dataset:
        ds = ds.map(vectorize, num_parallel_calls=AUTOTUNE)
        if training:
            ds = ds.shuffle(cfg.shuffle_buffer, seed=cfg.seed)
        return ds.batch(cfg.batch_size).prefetch(AUTOTUNE)

    return DatasetBundle(
        train=finalize(train_raw, training=True),
        val=finalize(val_raw, training=False),
        test=finalize(raw_test, training=False),
        vectorizer=vectorizer,
        vocab_size=vocab_size,
        train_size=n_train,
        val_size=n_val,
        test_size=n_test,
    )


# --------------------------------------------------------------------------- #
# Token-level NER variant (synthetic, fully self-contained).
# --------------------------------------------------------------------------- #

# Tiny synthetic corpus. Each entry is (tokens, BIO-tags).
# Tag scheme: O, B-PER, I-PER, B-LOC, I-LOC, B-ORG, I-ORG.
NER_TAGS: Tuple[str, ...] = (
    "O",
    "B-PER",
    "I-PER",
    "B-LOC",
    "I-LOC",
    "B-ORG",
    "I-ORG",
)

_SYNTHETIC_NER: List[Tuple[List[str], List[str]]] = [
    (["alice", "visited", "paris", "last", "week"],
     ["B-PER", "O", "B-LOC", "O", "O"]),
    (["bob", "smith", "works", "at", "google"],
     ["B-PER", "I-PER", "O", "O", "B-ORG"]),
    (["new", "york", "is", "a", "big", "city"],
     ["B-LOC", "I-LOC", "O", "O", "O", "O"]),
    (["microsoft", "hired", "carol"],
     ["B-ORG", "O", "B-PER"]),
    (["dave", "flew", "to", "san", "francisco"],
     ["B-PER", "O", "O", "B-LOC", "I-LOC"]),
]


def _expand_synthetic(n_copies: int) -> List[Tuple[List[str], List[str]]]:
    """Replicate the synthetic corpus to create a non-trivial dataset."""
    data: List[Tuple[List[str], List[str]]] = []
    for _ in range(n_copies):
        data.extend(_SYNTHETIC_NER)
    return data


def build_ner_datasets(
    cfg: Config = DEFAULT_CONFIG,
    n_copies: int = 200,
) -> DatasetBundle:
    """Build batched datasets for the token-level NER variant.

    A small synthetic corpus is replicated and vectorized at the token level.
    Labels are padded to ``cfg.sequence_length`` with the ``O`` tag index 0.
    """
    tf.random.set_seed(cfg.seed)
    np.random.seed(cfg.seed)

    samples = _expand_synthetic(n_copies)
    np.random.shuffle(samples)

    tag2id = {tag: i for i, tag in enumerate(NER_TAGS)}
    texts = [" ".join(tokens) for tokens, _ in samples]

    text_ds = tf.data.Dataset.from_tensor_slices(texts)
    vectorizer = build_vectorizer(text_ds, cfg, split_mode="whitespace")
    vocab_size = len(vectorizer.get_vocabulary())

    # Build padded label matrix aligned with sequence_length.
    seq_len = cfg.sequence_length
    label_matrix = np.zeros((len(samples), seq_len), dtype=np.int32)
    for row, (_, tags) in enumerate(samples):
        ids = [tag2id[t] for t in tags][:seq_len]
        label_matrix[row, : len(ids)] = ids

    token_ids = vectorizer(tf.constant(texts)).numpy()

    full = tf.data.Dataset.from_tensor_slices((token_ids, label_matrix))
    total = len(samples)
    n_test = int(total * 0.1)
    n_val = int(total * cfg.val_split)

    test_ds = full.take(n_test)
    remaining = full.skip(n_test)
    val_ds = remaining.take(n_val)
    train_ds = remaining.skip(n_val)
    n_train = total - n_test - n_val

    def finalize(ds: tf.data.Dataset, training: bool) -> tf.data.Dataset:
        if training:
            ds = ds.shuffle(cfg.shuffle_buffer, seed=cfg.seed)
        return ds.batch(cfg.batch_size).prefetch(AUTOTUNE)

    return DatasetBundle(
        train=finalize(train_ds, training=True),
        val=finalize(val_ds, training=False),
        test=finalize(test_ds, training=False),
        vectorizer=vectorizer,
        vocab_size=vocab_size,
        train_size=n_train,
        val_size=n_val,
        test_size=n_test,
    )
