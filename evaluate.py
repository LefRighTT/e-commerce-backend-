import json
import random
import sys
import urllib.request

from app.ml.embeddings import EmbeddingIndex
from app.ml.index import ProductIndex

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
K = 5

with urllib.request.urlopen(BASE + "/products", timeout=90) as res:
    products = json.loads(res.read())["products"]

tfidf = ProductIndex()
tfidf.build(products)
emb = EmbeddingIndex()
emb.build(products)


def precision(get_results):
    scores = []
    for p in products:
        results = get_results(p)
        if results:
            scores.append(sum(r["category"] == p["category"] for r in results) / len(results))
    return sum(scores) / len(scores)


random.seed(0)


def random_results(p):
    others = [q for q in products if q["_id"] != p["_id"]]
    return random.sample(others, K)


print(f"Products: {len(products)} | Categories: {len({p['category'] for p in products})}")
print(f"Random      precision@{K}: {precision(random_results):.3f}")
print(f"TF-IDF      precision@{K}: {precision(lambda p: tfidf.similar(p['_id'], K)):.3f}")
print(f"Embeddings  precision@{K}: {precision(lambda p: emb.similar(p['_id'], K)):.3f}")
