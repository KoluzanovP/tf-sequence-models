"""Small Transformer encoder classifier (Keras subclassing).

Implements a token-and-position embedding plus a stack of Transformer
encoder blocks (multi-head self-attention + feed-forward), followed by global
average pooling and a dense classification head.
"""

from __future__ import annotations

import tensorflow as tf

from config import Config, DEFAULT_CONFIG


class TokenAndPositionEmbedding(tf.keras.layers.Layer):
    """Sum of a token embedding and a learned positional embedding."""

    def __init__(self, max_len: int, vocab_size: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.token_emb = tf.keras.layers.Embedding(
            input_dim=vocab_size, output_dim=embed_dim, name="token_emb"
        )
        self.pos_emb = tf.keras.layers.Embedding(
            input_dim=max_len, output_dim=embed_dim, name="pos_emb"
        )

    def call(self, x):
        length = tf.shape(x)[-1]
        positions = tf.range(start=0, limit=length, delta=1)
        return self.token_emb(x) + self.pos_emb(positions)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            max_len=self.max_len,
            vocab_size=self.vocab_size,
            embed_dim=self.embed_dim,
        )
        return cfg


class TransformerEncoderBlock(tf.keras.layers.Layer):
    """A single pre-LN-style Transformer encoder block.

    Multi-head self-attention followed by a position-wise feed-forward
    network, each wrapped with a residual connection and layer norm.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

        self.attn = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim, name="mha"
        )
        self.ffn = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(ff_dim, activation="relu"),
                tf.keras.layers.Dense(embed_dim),
            ],
            name="ffn",
        )
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = tf.keras.layers.Dropout(dropout)
        self.drop2 = tf.keras.layers.Dropout(dropout)

    def call(self, inputs, training=False):
        attn_out = self.attn(inputs, inputs, training=training)
        attn_out = self.drop1(attn_out, training=training)
        out1 = self.norm1(inputs + attn_out)

        ffn_out = self.ffn(out1, training=training)
        ffn_out = self.drop2(ffn_out, training=training)
        return self.norm2(out1 + ffn_out)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            ff_dim=self.ff_dim,
            dropout=self.dropout_rate,
        )
        return cfg


def build_transformer(
    vocab_size: int,
    cfg: Config = DEFAULT_CONFIG,
    name: str = "transformer_classifier",
) -> tf.keras.Model:
    """Construct a small Transformer-encoder text classifier.

    Parameters
    ----------
    vocab_size:
        Effective vocabulary size.
    cfg:
        Project configuration providing transformer hyper-parameters.
    name:
        Keras model name.

    Returns
    -------
    tf.keras.Model
        A functional Keras model emitting class probabilities.
    """
    inputs = tf.keras.Input(shape=(cfg.sequence_length,), dtype="int64", name="tokens")

    x = TokenAndPositionEmbedding(
        max_len=cfg.sequence_length,
        vocab_size=vocab_size,
        embed_dim=cfg.embedding_dim,
        name="token_position_embedding",
    )(inputs)

    for i in range(cfg.transformer_num_blocks):
        x = TransformerEncoderBlock(
            embed_dim=cfg.embedding_dim,
            num_heads=cfg.transformer_num_heads,
            ff_dim=cfg.transformer_ff_dim,
            dropout=cfg.dropout,
            name=f"encoder_block_{i + 1}",
        )(x)

    x = tf.keras.layers.GlobalAveragePooling1D(name="gap")(x)
    x = tf.keras.layers.Dropout(cfg.dropout, name="dropout")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense")(x)

    if cfg.num_classes == 2:
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)
    else:
        outputs = tf.keras.layers.Dense(
            cfg.num_classes, activation="softmax", name="output"
        )(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)
