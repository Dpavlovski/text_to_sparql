"""
multilingual-e5-small embeddings, used as the model card specifies:

- every input is prefixed with "query: " or "passage: ";
- token embeddings are mean-pooled over the attention mask (not the CLS token);
- vectors are L2-normalised, so cosine similarity is a dot product.

Use kind="query" on both sides for symmetric similarity (question vs question, keyword vs
keyword); use "query" vs "passage" for asymmetric retrieval (keyword vs label+description).
Changing anything here invalidates stored vectors: bump `EMBEDDING_VERSION` in config.py.
"""
from functools import lru_cache
from typing import List, Literal

import torch
import torch.nn.functional as F
from loguru import logger

MODEL_NAME = "intfloat/multilingual-e5-small"
VECTOR_SIZE = 384
Kind = Literal["query", "passage"]


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class EmbeddingModel:
    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None):
        from transformers import AutoModel, AutoTokenizer

        logger.debug(f"Loading embedding model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device).eval()

    def embed_batch(self, texts: List[str], kind: Kind, batch_size: int = 32) -> List[List[float]]:
        prefixed = [f"{kind}: {t}" for t in texts]
        out: List[List[float]] = []
        with torch.no_grad():
            for i in range(0, len(prefixed), batch_size):
                inputs = self.tokenizer(prefixed[i:i + batch_size], padding=True, truncation=True,
                                        max_length=512, return_tensors="pt").to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                vecs = F.normalize(mean_pool(hidden, inputs["attention_mask"]), p=2, dim=1)
                out.extend(vecs.cpu().tolist())
        return out


@lru_cache(maxsize=1)
def get_embedder() -> EmbeddingModel:
    """Loaded on first use, not at import time."""
    return EmbeddingModel()


def embed_query(text: str) -> List[float]:
    return get_embedder().embed_batch([text], kind="query")[0]


def embed_passages(texts: List[str]) -> List[List[float]]:
    return get_embedder().embed_batch(texts, kind="passage")
