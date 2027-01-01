import asyncio
from contextlib import asynccontextmanager
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

from app.database import db
from app.ml.index import ProductIndex

router = APIRouter()

TTL_SECONDS = 30
_state = {"loaded_at": 0.0, "products": []}
_indexes = {"tfidf": ProductIndex(), "embeddings": None}
_embedding_lock = asyncio.Lock()


@asynccontextmanager
async def _guard(method):
    if method == "embeddings":
        async with _embedding_lock:
            yield
    else:
        yield


async def _products():
    if time.time() - _state["loaded_at"] > TTL_SECONDS:
        items = []
        async for p in db["products"].find():
            p["_id"] = str(p["_id"])
            items.append(p)
        _state["products"] = items
        _state["loaded_at"] = time.time()
    return _state["products"]


def _signature(products):
    return hash(tuple((p["_id"], p["name"], p.get("description", ""), p.get("category", "")) for p in products))


async def get_index(method: str):
    if method == "embeddings" and _indexes["embeddings"] is None:
        from app.ml.embeddings import EmbeddingIndex  # imported lazily: fastembed loads only when used
        _indexes["embeddings"] = EmbeddingIndex()
    index = _indexes[method]
    products = await _products()
    sig = _signature(products)
    if getattr(index, "signature", None) != sig or not index.ready():
        await run_in_threadpool(index.build, products)
        index.signature = sig
    return index


@router.get("/search")
async def search(
    q: str = Query(..., min_length=2),
    limit: int = Query(5, ge=1, le=20),
    method: Literal["tfidf", "embeddings"] = "tfidf",
):
    async with _guard(method):
        index = await get_index(method)
        results = await run_in_threadpool(index.search, q, limit)
    return {"query": q, "method": method, "results": results}


@router.get("/products/{id}/similar")
async def similar(
    id: str,
    limit: int = Query(5, ge=1, le=20),
    method: Literal["tfidf", "embeddings"] = "tfidf",
):
    async with _guard(method):
        index = await get_index(method)
        results = await run_in_threadpool(index.similar, id, limit)
    if results is None:
        raise HTTPException(status_code=404, detail="Product not found")
    return {"method": method, "results": results}
