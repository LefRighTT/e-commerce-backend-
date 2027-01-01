"""Portable, content-addressed cache for normalized product embeddings."""
import hashlib
from pathlib import Path

import numpy as np

CACHE_PATH = Path(__file__).resolve().parent / "artifacts" / "product_vectors.npz"


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_vectors(path, model_name):
    if path is None or not Path(path).is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["model"].item()) != model_name:
                return {}
            keys = data["keys"]
            vectors = data["vectors"]
            if vectors.ndim != 2 or len(keys) != len(vectors) or not np.isfinite(vectors).all():
                return {}
            return dict(zip(keys.tolist(), vectors.astype(np.float32, copy=False)))
    except (OSError, ValueError, KeyError, EOFError):
        return {}


def write_vectors(path, model_name, texts, vectors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        model=np.array(model_name),
        keys=np.array([text_key(text) for text in texts]),
        vectors=np.asarray(vectors, dtype=np.float32),
    )
