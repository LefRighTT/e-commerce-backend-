from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from app.ml.index import ProductIndex
from app.ml.vector_cache import CACHE_PATH, read_vectors, text_key

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CACHE_DIR = str(Path(__file__).resolve().parent.parent.parent / ".model_cache")

_model = None


def get_model():
    global _model
    if _model is None:
        _model = TextEmbedding(MODEL_NAME, cache_dir=CACHE_DIR, threads=1)
    return _model


def _normalize(m):
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(norms, np.finfo(np.float32).eps)


def encode_texts(texts):
    vectors = np.asarray(list(get_model().embed(texts, batch_size=8)), dtype=np.float32)
    return _normalize(vectors)


class EmbeddingIndex(ProductIndex):
    """Same interface as ProductIndex, but compares meaning instead of words."""

    def __init__(self):
        super().__init__()
        self.vectors = None

    def ready(self):
        return self.vectors is not None

    def build(self, products, cache_path=CACHE_PATH):
        self.products = products
        self.id_to_row = {p["_id"]: i for i, p in enumerate(products)}
        if not products:
            self.vectors = None
            return
        texts = [self._text(p) for p in products]
        cached = read_vectors(cache_path, MODEL_NAME)
        keys = [text_key(text) for text in texts]
        missing = [i for i, key in enumerate(keys) if key not in cached]
        if missing:
            vectors = encode_texts([texts[i] for i in missing])
            for i, vector in zip(missing, vectors):
                cached[keys[i]] = vector
        self.vectors = np.stack([cached[key] for key in keys])

    def search(self, query, k=5):
        if self.vectors is None:
            return []
        q = encode_texts([query])[0]
        return self._top(self.vectors @ q, k)

    def similar(self, product_id, k=5):
        row = self.id_to_row.get(product_id)
        if row is None or self.vectors is None:
            return None
        scores = self.vectors @ self.vectors[row]
        scores[row] = -1
        return self._top(scores, k)
