from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "category.joblib"


@lru_cache(maxsize=1)
def load_classifier():
    return joblib.load(MODEL_PATH)


def predict_categories(description: str, limit: int = 3):
    model = load_classifier()
    probabilities = model.predict_proba([description])[0]
    ranked = sorted(
        zip(model.classes_, probabilities),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return [
        {"category": str(category), "probability": round(float(probability), 4)}
        for category, probability in ranked[:limit]
    ]
