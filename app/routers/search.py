import time
from fastapi import APIRouter, HTTPException, Query
from app.database import db
from app.ml.index import ProductIndex

router = APIRouter()

_index = ProductIndex()
_built_at = 0.0
TTL_SECONDS = 30


async def get_index() -> ProductIndex:
    global _built_at
    if time.time() - _built_at > TTL_SECONDS or _index.matrix is None:
        products = []
        async for p in db["products"].find():
            p["_id"] = str(p["_id"])
            products.append(p)
        _index.build(products)
        _built_at = time.time()
    return _index


@router.get("/search")
async def search(q: str = Query(..., min_length=2), limit: int = Query(5, ge=1, le=20)):
    index = await get_index()
    return {"query": q, "results": index.search(q, limit)}


@router.get("/products/{id}/similar")
async def similar(id: str, limit: int = Query(5, ge=1, le=20)):
    index = await get_index()
    results = index.similar(id, limit)
    if results is None:
        raise HTTPException(status_code=404, detail="Product not found")
    return {"results": results}