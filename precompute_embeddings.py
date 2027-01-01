"""Build the product-vector cache from the versioned catalog snapshot."""
import json
from pathlib import Path

from app.ml.embeddings import MODEL_NAME, encode_texts
from app.ml.index import ProductIndex
from app.ml.vector_cache import CACHE_PATH, write_vectors


def main():
    products = json.loads(Path("data/products.json").read_text(encoding="utf-8"))
    texts = [ProductIndex._text(product) for product in products]
    if not texts:
        raise ValueError("The catalog snapshot is empty")
    write_vectors(CACHE_PATH, MODEL_NAME, texts, encode_texts(texts))
    print(f"Precomputed {len(texts)} product vectors")


if __name__ == "__main__":
    main()
