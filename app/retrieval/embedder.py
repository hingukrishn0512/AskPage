"""HuggingFace SentenceTransformers embedding wrapper (BAAI/bge-small-en-v1.5)."""

from __future__ import annotations

import gc
import importlib.util
import logging
import math
from typing import Protocol

import httpx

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

    def unload(self) -> None:
        """Release the loaded model from memory (used in low-memory environments)."""
        if self._model is not None:
            self._model = None
            gc.collect()

    def _load_model(self):
        if self._model is None:
            settings = get_settings()
            if settings.low_memory_mode:
                from app.retrieval.reranker import get_reranker

                get_reranker().unload()

            import torch
            from sentence_transformers import SentenceTransformer

            if self.device == "cpu":
                try:
                    torch.set_num_threads(max(1, settings.torch_num_threads))
                except RuntimeError:
                    pass
            logger.info("Loading embedding model %s on %s...", self.model_name, self.device)
            load_kwargs = {"device": self.device, "model_kwargs": {"low_cpu_mem_usage": True}}
            try:
                self._model = SentenceTransformer(
                    self.model_name, local_files_only=True, **load_kwargs
                )
            except TypeError:
                self._model = SentenceTransformer(self.model_name, device=self.device)
            except Exception:
                try:
                    self._model = SentenceTransformer(self.model_name, **load_kwargs)
                except TypeError:
                    self._model = SentenceTransformer(self.model_name, device=self.device)
            gc.collect()
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed passage chunks in batches with L2 normalization."""
        if not texts:
            return []
        import torch

        model = self._load_model()
        with torch.inference_mode():
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        result = [vec.tolist() for vec in vectors]
        gc.collect()
        return result

    def embed_query(self, query: str) -> list[float]:
        """Embed query using BGE retrieval instruction when applicable."""
        import torch

        model = self._load_model()
        text = query.strip()
        if "bge" in self.model_name.lower() and not text.startswith(BGE_QUERY_INSTRUCTION):
            text = f"{BGE_QUERY_INSTRUCTION}{text}"
        with torch.inference_mode():
            vector = model.encode(
                [text],
                batch_size=1,
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
        return vector.tolist()


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


class HuggingFaceAPIEmbedder:
    """Zero-PyTorch embedder using Hugging Face Router OpenAI-compatible embeddings API."""

    def __init__(
        self,
        api_token: str,
        model_name: str | None = None,
        endpoint_url: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self.api_token = api_token
        self.model_name = model_name or settings.embedding_model
        self.endpoint_url = endpoint_url or settings.hf_embeddings_url
        self.batch_size = min(32, batch_size or settings.embedding_batch_size)

    def unload(self) -> None:
        """No local model weights held in RAM."""

    def _extract_vectors(self, body: object, expected: int) -> list[list[float]]:
        """Parse both OpenAI /v1/embeddings dicts and native hf-inference JSON arrays."""
        if isinstance(body, dict) and isinstance(body.get("data"), list):
            data = body["data"]
            if len(data) != expected:
                raise RuntimeError("Unexpected response length from Hugging Face embeddings API.")
            ordered = sorted(data, key=lambda item: item.get("index", 0))
            return [_l2_normalize([float(x) for x in item["embedding"]]) for item in ordered]

        if isinstance(body, list):
            if expected == 1 and body and isinstance(body[0], (int, float)):
                return [_l2_normalize([float(x) for x in body])]
            if len(body) != expected:
                raise RuntimeError(
                    f"Hugging Face returned {len(body)} embeddings for {expected} inputs."
                )
            vectors: list[list[float]] = []
            for item in body:
                if item and isinstance(item[0], list):
                    # Mean-pool 2D token embeddings [seq_len, dim] -> [dim]
                    seq_len = len(item)
                    dim = len(item[0])
                    pooled = [sum(float(tok[d]) for tok in item) / seq_len for d in range(dim)]
                    vectors.append(_l2_normalize(pooled))
                else:
                    vectors.append(_l2_normalize([float(x) for x in item]))
            return vectors

        raise RuntimeError(f"Unexpected response format from Hugging Face API: {str(body)[:200]}")

    def _call_api(self, inputs: list[str]) -> list[list[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        is_openai_fmt = self.endpoint_url.rstrip("/").endswith("/embeddings")
        payload = (
            {"model": self.model_name, "input": inputs}
            if is_openai_fmt
            else {"inputs": inputs, "options": {"wait_for_model": True}}
        )
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(self.endpoint_url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Hugging Face embeddings API returned HTTP {resp.status_code}: {resp.text[:240]}"
                )
            body = resp.json()
        return self._extract_vectors(body, expected=len(inputs))

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed passage chunks in small batches via HTTPS with zero local RAM overhead."""
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            all_vectors.extend(self._call_api(texts[start : start + self.batch_size]))
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed query using BGE retrieval instruction when applicable."""
        text = query.strip()
        if "bge" in self.model_name.lower() and not text.startswith(BGE_QUERY_INSTRUCTION):
            text = f"{BGE_QUERY_INSTRUCTION}{text}"
        return self._call_api([text])[0]


class FastEmbedEmbedder:
    """Lightweight ONNX Runtime embedder (no PyTorch, ~67MB INT8 BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.batch_size = min(16, batch_size or settings.embedding_batch_size)
        self.threads = max(1, settings.torch_num_threads)
        self._model = None

    def unload(self) -> None:
        """Release ONNX session from memory."""
        if self._model is not None:
            self._model = None
            gc.collect()

    def _load_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            logger.info(
                "Loading FastEmbed ONNX model %s (threads=%d)...", self.model_name, self.threads
            )
            self._model = TextEmbedding(model_name=self.model_name, threads=self.threads)
            gc.collect()
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed passage chunks in small batches with L2 normalization."""
        if not texts:
            return []
        model = self._load_model()
        vectors = list(model.embed(texts, batch_size=self.batch_size))
        result = [_l2_normalize([float(x) for x in vec]) for vec in vectors]
        gc.collect()
        return result

    def embed_query(self, query: str) -> list[float]:
        """Embed query using BGE retrieval instruction when applicable."""
        model = self._load_model()
        text = query.strip()
        if "bge" in self.model_name.lower() and not text.startswith(BGE_QUERY_INSTRUCTION):
            text = f"{BGE_QUERY_INSTRUCTION}{text}"
        vec = next(iter(model.embed([text], batch_size=1)))
        return _l2_normalize([float(x) for x in vec])


_embedder_instance: BaseEmbedder | None = None


def reset_embedder() -> None:
    """Clear cached embedder singleton (used in tests or config reloads)."""
    global _embedder_instance
    _embedder_instance = None


def get_embedder() -> BaseEmbedder:
    """Return configured embedder (prefers zero-PyTorch FastEmbed ONNX when installed)."""
    global _embedder_instance
    if _embedder_instance is None:
        settings = get_settings()
        provider = settings.embedding_provider
        if provider == "fastembed":
            logger.info("Using FastEmbed ONNX embedder (%s).", settings.embedding_model)
            _embedder_instance = FastEmbedEmbedder()
        elif provider == "hf_api":
            token = (settings.hf_token or "").strip()
            if not token:
                raise RuntimeError("EMBEDDING_PROVIDER='hf_api' requires HF_TOKEN to be set.")
            logger.info("Using Hugging Face API embedder (%s).", settings.embedding_model)
            _embedder_instance = HuggingFaceAPIEmbedder(api_token=token)
        elif provider == "local":
            _embedder_instance = SentenceTransformerEmbedder()
        elif importlib.util.find_spec("fastembed") is not None:
            logger.info("Auto-selected FastEmbed ONNX embedder (%s).", settings.embedding_model)
            _embedder_instance = FastEmbedEmbedder()
        else:
            _embedder_instance = SentenceTransformerEmbedder()
    return _embedder_instance
