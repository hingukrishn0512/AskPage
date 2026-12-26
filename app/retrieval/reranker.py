"""Cross-Encoder reranker with calibrated sigmoid scoring and threshold filtering."""

from __future__ import annotations

import gc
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

    def unload(self) -> None:
        """Release the loaded model from memory (used in low-memory environments)."""
        if self._model is not None:
            self._model = None
            gc.collect()

    def _load_model(self):
        if self._model is None:
            settings = get_settings()
            if settings.low_memory_mode:
                from app.retrieval.embedder import get_embedder

                get_embedder().unload()

            import torch
            from sentence_transformers import CrossEncoder

            if self.device == "cpu":
                try:
                    torch.set_num_threads(max(1, settings.torch_num_threads))
                except RuntimeError:
                    pass
            logger.info("Loading cross-encoder reranker %s on %s...", self.model_name, self.device)
            load_kwargs = {
                "device": self.device,
                "max_length": 320,
                "model_kwargs": {"low_cpu_mem_usage": True},
            }
            try:
                self._model = CrossEncoder(
                    self.model_name, local_files_only=True, **load_kwargs
                )
            except TypeError:
                self._model = CrossEncoder(self.model_name, device=self.device, max_length=320)
            except Exception:
                try:
                    self._model = CrossEncoder(self.model_name, **load_kwargs)
                except TypeError:
                    self._model = CrossEncoder(self.model_name, device=self.device, max_length=320)
            gc.collect()
        return self._model

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        """Score (query, chunk_text) pairs and normalize logits to [0, 1]."""
        if not texts:
            return []
        settings = get_settings()
        skip_local_torch = (not settings.enable_local_reranker) or (
            settings.low_memory_mode
            and (
                settings.embedding_provider == "hf_api"
                or (settings.embedding_provider == "auto" and bool((settings.hf_token or "").strip()))
            )
        )
        if skip_local_torch:
            # Lightweight zero-PyTorch lexical overlap fallback to avoid OOM on 512 MB hosts
            q_terms = {t for t in query.lower().split() if len(t) > 2}
            fallback_scores: list[float] = []
            for text in texts:
                t_terms = {t for t in text.lower().split() if len(t) > 2}
                if not q_terms:
                    fallback_scores.append(0.5)
                else:
                    overlap = len(q_terms & t_terms) / len(q_terms)
                    fallback_scores.append(round(min(0.95, max(0.05, overlap)), 6))
            return fallback_scores

        import torch

        model = self._load_model()
        pairs = [(query, text) for text in texts]
        with torch.inference_mode():
            raw_scores = model.predict(pairs, show_progress_bar=False)

        normalized: list[float] = []
        for s in raw_scores:
            val = float(s)
            # BGE/MS-MARCO CrossEncoder outputs unbounded logits unless activation is set;
            # sigmoid maps [-inf, +inf] cleanly into (0, 1) for threshold comparison.
            normalized.append(round(_sigmoid(val), 6))
        if settings.low_memory_mode:
            self.unload()
        else:
            gc.collect()
        return normalized


_reranker_instance: CrossEncoderReranker | None = None


def get_reranker() -> CrossEncoderReranker:
    """Return singleton CrossEncoderReranker instance."""
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = CrossEncoderReranker()
    return _reranker_instance
