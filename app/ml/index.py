import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class ProductIndex:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = None
        self.products = []
        self.id_to_row = {}

    @staticmethod
    def _text(p):
        # name counts double so title matches rank higher
        return f"{p['name']} {p['name']} {p.get('category', '')} {p.get('description', '')}"

    def build(self, products):
        self.products = products
        self.id_to_row = {p["_id"]: i for i, p in enumerate(products)}
        try:
            self.matrix = self.vectorizer.fit_transform([self._text(p) for p in products])
        except ValueError:  # empty catalog -> empty vocabulary
            self.matrix = None
    
    def ready(self):
        return self.matrix is not None

    def search(self, query, k=5):
        if self.matrix is None:
            return []
        q = self.vectorizer.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()
        return self._top(scores, k)

    def similar(self, product_id, k=5):
        row = self.id_to_row.get(product_id)
        if row is None or self.matrix is None:
            return None
        scores = (self.matrix @ self.matrix[row].T).toarray().ravel()
        scores[row] = -1  # never recommend the product to itself
        return self._top(scores, k)

    def _top(self, scores, k):
        order = np.argsort(scores)[::-1][:k]
        return [
            {**self.products[i], "score": round(float(scores[i]), 4)}
            for i in order
            if scores[i] > 0
        ]