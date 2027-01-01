from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, StringConstraints
from typing import Annotated

from app.ml.classifier import predict_categories

router = APIRouter()


class CategoryRequest(BaseModel):
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=4000)]


class CategoryPrediction(BaseModel):
    category: str
    probability: float


class CategoryResponse(BaseModel):
    predictions: list[CategoryPrediction]


@router.post("/predict-category", response_model=CategoryResponse)
def predict_category(request: CategoryRequest):
    try:
        predictions = predict_categories(request.description)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Category model is not available") from exc
    return {"predictions": predictions}
