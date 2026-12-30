from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from app.ml.index import ProductIndex

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CACHE_DIR = str(Path(__file__).resolve().parent.parent.parent / ".model_cache")

_model = None


def get_model():
    global _model
    if _model is None:
        _model = TextEmbedding(MODEL_NAME, cache_dir=CACHE_DIR)
    return _model


def _normalize(m):
    return m / np.linalg.norm(m, axis=1, keepdims=True)


class EmbeddingIndex(ProductIndex):
    """Same interface as ProductIndex, but compares meaning instead of words."""

    def __init__(self):
        super().__init__()
        self.vectors = None

    def ready(self):
        return self.vectors is not None

    def build(self, products):
        self.products = products
        self.id_to_row = {p["_id"]: i for i, p in enumerate(products)}
        if not products:
            self.vectors = None
            return
        vecs = np.array(list(get_model().embed([self._text(p) for p in products])))
        self.vectors = _normalize(vecs)

    def search(self, query, k=5):
        if self.vectors is None:
            return []
        q = _normalize(np.array(list(get_model().embed([query]))))[0]
        return self._top(self.vectors @ q, k)

    def similar(self, product_id, k=5):
        row = self.id_to_row.get(product_id)
        if row is None or self.vectors is None:
            return None
        scores = self.vectors @ self.vectors[row]
        scores[row] = -1
        return self._top(scores, k)
