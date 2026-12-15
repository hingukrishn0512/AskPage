"""Cross-Encoder reranker with calibrated sigmoid scoring and threshold filtering."""

from __future__ import annotations

import logging
import math

from app.config import get_settings

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid normalizing raw logits into (0, 1)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Lazy-loading HuggingFace Cross-Encoder reranker."""

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.reranker_model
        self.device = device or settings.embedding_device
        self._model = None

    def _load_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            if self.device == "cpu":
                try:
                    torch.set_num_threads(2)
                except RuntimeError:
                    pass
            logger.info("Loading cross-encoder reranker %s on %s...", self.model_name, self.device)
            try:
                self._model = CrossEncoder(
                    self.model_name, device=self.device, max_length=320, local_files_only=True
                )
            except Exception:
                self._model = CrossEncoder(self.model_name, device=self.device, max_length=320)
        return self._model

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        """Score (query, chunk_text) pairs and normalize logits to [0, 1]."""
        if not texts:
            return []
        model = self._load_model()
        pairs = [(query, text) for text in texts]
        raw_scores = model.predict(pairs, show_progress_bar=False)

        normalized: list[float] = []
        for s in raw_scores:
            val = float(s)
            # BGE/MS-MARCO CrossEncoder outputs unbounded logits unless activation is set;
            # sigmoid maps [-inf, +inf] cleanly into (0, 1) for threshold comparison.
            normalized.append(round(_sigmoid(val), 6))
        return normalized


_reranker_instance: CrossEncoderReranker | None = None


def get_reranker() -> CrossEncoderReranker:
    """Return singleton CrossEncoderReranker instance."""
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = CrossEncoderReranker()
    return _reranker_instance
