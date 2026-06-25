"""Bidirectional LSTM classifier.

A standard embedding -> BiLSTM -> dense classification head. The model uses
``mask_zero=True`` so that padding tokens produced by the data pipeline are
ignored by the recurrent layers.
"""

from __future__ import annotations

import tensorflow as tf

from config import Config, DEFAULT_CONFIG


def build_bilstm(
    vocab_size: int,
    cfg: Config = DEFAULT_CONFIG,
    name: str = "bilstm_classifier",
) -> tf.keras.Model:
    """Construct a BiLSTM text classifier.

    Parameters
    ----------
    vocab_size:
        Effective vocabulary size (embedding input dimension).
    cfg:
        Project configuration with ``embedding_dim``, ``lstm_units`` and
        ``dropout``.
    name:
        Keras model name.

    Returns
    -------
    tf.keras.Model
        A functional Keras model emitting class logits-as-probabilities.
    """
    inputs = tf.keras.Input(shape=(cfg.sequence_length,), dtype="int64", name="tokens")

    x = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=cfg.embedding_dim,
        mask_zero=True,
        name="embedding",
    )(inputs)

    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(cfg.lstm_units, return_sequences=True),
        name="bilstm_1",
    )(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(cfg.lstm_units),
        name="bilstm_2",
    )(x)

    x = tf.keras.layers.Dropout(cfg.dropout, name="dropout")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense")(x)

    if cfg.num_classes == 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)
    else:
        outputs = tf.keras.layers.Dense(
            cfg.num_classes, activation="softmax", name="output"
        )(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)
