"""GRU classifier.

A lighter recurrent baseline than the BiLSTM: embedding -> stacked GRU ->
dense head. GRUs have fewer parameters than LSTMs while often matching their
accuracy on short/medium sequences.
"""

from __future__ import annotations

import tensorflow as tf

from config import Config, DEFAULT_CONFIG


def build_gru(
    vocab_size: int,
    cfg: Config = DEFAULT_CONFIG,
    name: str = "gru_classifier",
) -> tf.keras.Model:
    """Construct a GRU text classifier.

    Parameters
    ----------
    vocab_size:
        Effective vocabulary size (embedding input dimension).
    cfg:
        Project configuration with ``embedding_dim``, ``gru_units`` and
        ``dropout``.
    name:
        Keras model name.

    Returns
    -------
    tf.keras.Model
        A functional Keras model emitting class probabilities.
    """
    inputs = tf.keras.Input(shape=(cfg.sequence_length,), dtype="int64", name="tokens")

    x = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=cfg.embedding_dim,
        mask_zero=True,
        name="embedding",
    )(inputs)

    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(cfg.gru_units, return_sequences=True),
        name="bigru_1",
    )(x)
    x = tf.keras.layers.GRU(cfg.gru_units, name="gru_2")(x)

    x = tf.keras.layers.Dropout(cfg.dropout, name="dropout")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense")(x)

    if cfg.num_classes == 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)
    else:
        outputs = tf.keras.layers.Dense(
            cfg.num_classes, activation="softmax", name="output"
        )(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)
