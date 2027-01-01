from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.routers import products
from app.routers import auth
from app.routers import search
from app.routers import classifier

app = FastAPI(
    title="E-commerce API",
    description=(
        "REST API for an online store: JWT auth with customer/admin roles, "
        "product catalog, cart, orders with atomic stock updates, "
        "and product search and similar-item recommendations."
    ),
    version="1.0.0",
)

app.include_router(products.router)
app.include_router(auth.router)
app.include_router(search.router)
app.include_router(classifier.router)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html")
