"""Model factories for the sequence-modelling experiments.

Each builder returns a compiled-ready ``tf.keras.Model``. The
:func:`build_model` dispatcher maps the friendly names declared in
``config.Config.model_choices`` to the concrete factories.
"""

from __future__ import annotations

from typing import Callable, Dict

import tensorflow as tf

from config import Config, DEFAULT_CONFIG
from .bilstm import build_bilstm
from .gru import build_gru
from .transformer import build_transformer, TransformerEncoderBlock

_FACTORIES: Dict[str, Callable[..., tf.keras.Model]] = {
    "bilstm": build_bilstm,
    "gru": build_gru,
    "transformer": build_transformer,
}


def build_model(
    name: str,
    vocab_size: int,
    cfg: Config = DEFAULT_CONFIG,
) -> tf.keras.Model:
    """Build a model by friendly name.

    Parameters
    ----------
    name:
        One of ``"bilstm"``, ``"gru"`` or ``"transformer"``.
    vocab_size:
        Effective vocabulary size from the data pipeline.
    cfg:
        Project configuration.
    """
    if name not in _FACTORIES:
        raise ValueError(
            f"Unknown model '{name}'. Choices: {sorted(_FACTORIES)}"
        )
    return _FACTORIES[name](vocab_size=vocab_size, cfg=cfg)


__all__ = [
    "build_model",
    "build_bilstm",
    "build_gru",
    "build_transformer",
    "TransformerEncoderBlock",
]
