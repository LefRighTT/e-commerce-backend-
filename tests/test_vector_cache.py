import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.ml.embeddings import EmbeddingIndex, MODEL_NAME
from app.ml.vector_cache import read_vectors, text_key, write_vectors


class VectorCacheTests(unittest.TestCase):
    def test_cached_and_changed_products_keep_catalog_order(self):
        products = [
            {"_id": "1", "name": "Lipstick", "category": "beauty"},
            {"_id": "2", "name": "New item", "category": "home"},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.npz"
            text = EmbeddingIndex._text(products[0])
            write_vectors(path, MODEL_NAME, [text], np.array([[1, 0]], dtype=np.float32))
            self.assertIn(text_key(text), read_vectors(path, MODEL_NAME))
            self.assertEqual(read_vectors(path, "different-model"), {})
            with patch("app.ml.embeddings.encode_texts", return_value=np.array([[0, 1]], dtype=np.float32)) as encode:
                index = EmbeddingIndex()
                index.build(products, cache_path=path)
            encode.assert_called_once_with([EmbeddingIndex._text(products[1])])
            np.testing.assert_array_equal(index.vectors, [[1, 0], [0, 1]])

    def test_missing_or_invalid_cache_is_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.npz"
            self.assertEqual(read_vectors(path, MODEL_NAME), {})
            path.write_bytes(b"invalid")
            self.assertEqual(read_vectors(path, MODEL_NAME), {})


if __name__ == "__main__":
    unittest.main()
