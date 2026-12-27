"""Bounded-thread-pool async wrapper around fastembed ONNX embeddings."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastembed import TextEmbedding


class AsyncEmbedder:
    """Runs BAAI/bge-small-en-v1.5 ONNX inference off the main asyncio event loop."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", max_workers: int = 2) -> None:
        self._model_name = model_name
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="embedder")
        self._model: TextEmbedding | None = None

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    async def warmup(self) -> None:
        """Load ONNX model weights into memory ahead of serving traffic."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._get_model)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        return [vec.tolist() for vec in model.embed(texts)]

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query string asynchronously."""
        loop = asyncio.get_running_loop()
        vectors = await loop.run_in_executor(self._executor, self._embed_sync, [text])
        return vectors[0]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents asynchronously."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._embed_sync, texts)

    def close(self) -> None:
        """Shutdown worker thread pool."""
        self._executor.shutdown(wait=False)
