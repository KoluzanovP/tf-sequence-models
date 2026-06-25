"""Data package: tf.data pipelines and text vectorization helpers."""

from .pipeline import (
    build_classification_datasets,
    build_ner_datasets,
    build_vectorizer,
    DatasetBundle,
)

__all__ = [
    "build_classification_datasets",
    "build_ner_datasets",
    "build_vectorizer",
    "DatasetBundle",
]
