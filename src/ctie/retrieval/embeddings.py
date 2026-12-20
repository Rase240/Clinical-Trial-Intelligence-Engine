"""Turn text into vectors with a small model that runs on this computer."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from fastembed import TextEmbedding
from numpy.typing import NDArray
from tokenizers import Tokenizer

type Vectors = NDArray[np.float32]


class Embedder(Protocol):
    """What the rest of the code needs from an embedding model. Tests pass in a fake one."""

    def count_tokens(self, texts: Sequence[str]) -> list[int]: ...
    def embed_documents(self, texts: Sequence[str]) -> Vectors: ...
    def embed_query(self, text: str) -> Vectors: ...


class LocalEmbedder:
    def __init__(
        self, model_name: str, cache_dir: Path, providers: Sequence[str] | None = None
    ) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir), providers=providers)
        # The model's own tokenizer stops at 512 tokens. We need true lengths to chunk by,
        # so count with a copy that never truncates.
        self._counter = Tokenizer.from_str(self._model.model.tokenizer.to_str())  # type: ignore[attr-defined]
        self._counter.no_truncation()
        self._counter.no_padding()

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        encodings = self._counter.encode_batch_fast(list(texts), add_special_tokens=False)
        return [len(encoding.ids) for encoding in encodings]

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        vectors = self._model.embed(list(texts), batch_size=len(texts))
        return np.asarray(list(vectors), dtype=np.float32)

    def embed_query(self, text: str) -> Vectors:
        return np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)
