"""HuggingFace SentenceTransformers embedding wrapper (BAAI/bge-small-en-v1.5)."""

from __future__ import annotations

import logging
import os
from typing import Protocol

from app.config import get_settings

logger = logging.getLogger(__name__)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class BaseEmbedder(Protocol):
    """Protocol enabling clean dependency injection and mocked test doubles."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document passage strings."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user search query."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading HuggingFace embedder producing L2-normalized dense vectors."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device
        self.batch_size = batch_size or settings.embedding_batch_size
        self._model = None

    def _load_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            if self.device == "cpu":
                try:
                    threads = max(4, min(8, os.cpu_count() or 4))
                    torch.set_num_threads(threads)
                except RuntimeError:
                    pass
            logger.info("Loading embedding model %s on %s...", self.model_name, self.device)
            try:
                self._model = SentenceTransformer(
                    self.model_name, device=self.device, local_files_only=True
                )
            except Exception:
                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed passage chunks in batches with L2 normalization."""
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embed query using BGE retrieval instruction when applicable."""
        model = self._load_model()
        text = query.strip()
        if "bge" in self.model_name.lower() and not text.startswith(BGE_QUERY_INSTRUCTION):
            text = f"{BGE_QUERY_INSTRUCTION}{text}"
        vector = model.encode(
            [text],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()


_embedder_instance: SentenceTransformerEmbedder | None = None


def get_embedder() -> SentenceTransformerEmbedder:
    """Return singleton SentenceTransformerEmbedder instance."""
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = SentenceTransformerEmbedder()
    return _embedder_instance
