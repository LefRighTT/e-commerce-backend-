"""Train and evaluate the product category classifier from a catalog snapshot."""
import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "products.json"
DEFAULT_MODEL = ROOT / "app" / "ml" / "artifacts" / "category.joblib"
DEFAULT_METRICS = ROOT / "reports" / "category_metrics.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()

    products = json.loads(args.data.read_text(encoding="utf-8"))
    texts = [p["description"] for p in products]
    labels = [p["category"] for p in products]
    train_x, test_x, train_y, test_y = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    model.fit(train_x, train_y)
    predicted = model.predict(test_x)
    classes = model.classes_.tolist()
    matrix = confusion_matrix(test_y, predicted, labels=classes)
    confusions = sorted(
        (
            {"actual": actual, "predicted": guess, "count": int(matrix[i, j])}
            for i, actual in enumerate(classes)
            for j, guess in enumerate(classes)
            if i != j and matrix[i, j] > 0
        ),
        key=lambda item: (-item["count"], item["actual"], item["predicted"]),
    )
    metrics = {
        "products": len(products),
        "categories": len(classes),
        "train_size": len(train_y),
        "test_size": len(test_y),
        "train_accuracy": float(accuracy_score(train_y, model.predict(train_x))),
        "test_accuracy": float(accuracy_score(test_y, predicted)),
        "classes": classes,
        "confusion_matrix": matrix.tolist(),
        "most_confused": confusions[:3],
        "random_state": 42,
        "test_fraction": 0.25,
    }
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("classes", "confusion_matrix")}, indent=2))

    # Refit on the full snapshot after measuring the held out split.
    model.fit(texts, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
