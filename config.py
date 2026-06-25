"""Central configuration for the TensorFlow Sequence Models project.

All hyper-parameters and paths are collected in a single immutable
:class:`Config` dataclass so that training, evaluation and the notebooks
share one consistent source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Tuple


# Project root = directory that contains this file.
ROOT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    """Immutable experiment configuration.

    Attributes
    ----------
    task:
        Either ``"classification"`` (sentence-level sentiment) or ``"ner"``
        (token-level tagging). The data pipeline branches on this value.
    dataset_name:
        ``tensorflow_datasets`` identifier used for the classification task.
    max_tokens:
        Vocabulary size for the ``TextVectorization`` layer.
    sequence_length:
        Fixed padded/truncated sequence length fed to the models.
    embedding_dim:
        Dimensionality of the trainable embedding layer.
    """

    # ------------------------------------------------------------------ task
    task: str = "classification"            # "classification" | "ner"
    dataset_name: str = "imdb_reviews"
    num_classes: int = 2

    # ----------------------------------------------------------- vocabulary
    max_tokens: int = 20_000
    sequence_length: int = 250
    embedding_dim: int = 128

    # --------------------------------------------------------------- models
    lstm_units: int = 64
    gru_units: int = 64
    transformer_num_heads: int = 4
    transformer_ff_dim: int = 128
    transformer_num_blocks: int = 1
    dropout: float = 0.3

    # ------------------------------------------------------------- training
    batch_size: int = 64
    epochs: int = 5
    learning_rate: float = 1e-3
    val_split: float = 0.1
    shuffle_buffer: int = 10_000
    seed: int = 42

    # ---------------------------------------------------------------- paths
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    checkpoints_dir: Path = ROOT_DIR / "checkpoints"
    logs_dir: Path = ROOT_DIR / "logs"

    # Friendly names used to look up a model factory in models/__init__.py.
    model_choices: Tuple[str, ...] = ("bilstm", "gru", "transformer")

    def as_dict(self) -> Dict:
        """Return a JSON-serialisable view of the configuration."""
        d = asdict(self)
        for key in ("artifacts_dir", "checkpoints_dir", "logs_dir"):
            d[key] = str(d[key])
        return d

    def ensure_dirs(self) -> None:
        """Create the artifact/checkpoint/log directories if missing."""
        for path in (self.artifacts_dir, self.checkpoints_dir, self.logs_dir):
            Path(path).mkdir(parents=True, exist_ok=True)


# A module-level default instance for convenient imports.
DEFAULT_CONFIG = Config()
