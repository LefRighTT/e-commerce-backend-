# E-commerce REST API

A FastAPI backend for a small online store. It includes JWT authentication, role-protected product management, carts, orders with stock checks, and product search with TF-IDF or local text embeddings.

## Live demo

- API: https://e-commerce-backend-tr48.onrender.com
- Interactive API docs: https://e-commerce-backend-tr48.onrender.com/docs

## Features

- Register and log in with email and password; passwords are hashed and login returns a bearer token.
- Browse and filter products by category, price, and name.
- Add products to a cart and change or remove cart items.
- Place orders with stock checks, stock updates, and cart clearing.
- View customer orders and update order status with an admin account.
- Search products and find similar products with TF-IDF or FastEmbed embeddings.
- Cache the unfiltered product list in Redis; product routes continue when Redis is unavailable.

## Stack

Python 3.11, FastAPI, MongoDB, Redis, Pydantic, scikit-learn, and FastEmbed. The service is deployed on Render with Docker.

## Run locally

### Requirements

- Python 3.11
- A MongoDB instance
- Redis is optional; the API can run without it

Create a virtual environment and install packages:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env`, then set `MONGODB_URL`, `DB_NAME`, and a new random `SECRET_KEY`. Generate one with `python -c "import secrets; print(secrets.token_hex(32))"`. Set `REDIS_URL` if Redis is available. Keep `.env` out of Git and never reuse production credentials locally.

Start the API:

```powershell
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to explore the routes.

### Docker

With a configured `.env` file:

```powershell
docker build -t ecommerce-api .
docker run --rm --env-file .env -p 8000:8000 ecommerce-api
```

The image preloads the FastEmbed model during its build.

## API routes

| Method | Route | Access | Purpose |
| --- | --- | --- | --- |
| `POST` | `/register` | Public | Create a customer account |
| `POST` | `/login` | Public | Get a bearer token |
| `GET` | `/products` | Public | List products; supports category, price, name, page, and limit filters |
| `GET` | `/products/{id}` | Public | Get one product |
| `POST` | `/products` | Admin | Create a product |
| `PUT` | `/products/{id}` | Admin | Replace product fields |
| `DELETE` | `/products/{id}` | Admin | Delete a product |
| `GET` | `/products/cart` | Customer | View the current cart |
| `POST` | `/products/cart` | Customer | Add a product to the cart |
| `PATCH` | `/products/cart/{product_id}` | Customer | Set an item quantity |
| `DELETE` | `/products/cart/{product_id}` | Customer | Remove an item from the cart |
| `POST` | `/orders` | Customer | Place an order |
| `GET` | `/orders` | Customer | List the current customer's orders |
| `GET` | `/orders/{id}` | Customer | Get one of the current customer's orders |
| `PATCH` | `/orders/{id}/status` | Admin | Change an order status |
| `POST` | `/predict-category` | Public | Predict the top three categories from a description |
| `GET` | `/search` | Public | Search products with `method=tfidf` or `method=embeddings` |
| `GET` | `/products/{id}/similar` | Public | Find similar products with either search method |

Registration creates customer accounts. Product management and order status updates require an account with the admin role.

## Seed sample products

`seed_products.py` imports products from DummyJSON and skips names already in the catalog. It prompts for an existing admin account:

```powershell
python seed_products.py http://127.0.0.1:8000
```

## ML evaluation

The similarity evaluation used 194 products across 24 categories. It measures how often recommended products share the source product's category.

| Method | Precision@5 |
| --- | ---: |
| Random | 0.068 |
| TF-IDF | 0.672 |
| FastEmbed embeddings | 0.779 |

Embeddings scored 0.107 higher than TF-IDF on this catalog. Category agreement is a proxy for relevance, and these results measure similar products rather than search queries. The evaluation averages category agreement over returned results and skips queries with no results.

Run the comparison with

```powershell
python evaluate.py https://e-commerce-backend-tr48.onrender.com
```

## Product category classifier

The classifier predicts the three most likely catalog categories from a product description. It uses word and character TF-IDF features and logistic regression trained on the versioned catalog snapshot in `data/products.json`.

Train and evaluate locally with

```powershell
python train.py
```

The script uses a stratified 75/25 split with a fixed random seed. It selects regularization and class weighting by two-fold cross-validation on the training split. It prints training and held-out accuracy and the three largest directional confusions. The full confusion matrix is written to `reports/category_metrics.json`. After evaluation, the pipeline is refitted on the complete snapshot and saved to `app/ml/artifacts/category.joblib`. Docker trains the model during the image build.

### Measured results

The training run used 145 training products and 49 held-out products from the 194-product snapshot.

| Metric | Accuracy |
| --- | ---: |
| Training | 100.0% |
| Held-out | 81.6% |
| Training cross-validation | 71.1% |

The largest confusion was mobile accessories predicted as kitchen accessories in the initial word-only model. After adding character features and class weighting, the most frequent errors were groceries predicted as kitchen accessories (2), furniture predicted as home decoration (1), and kitchen accessories predicted as mobile accessories (1). Several other pairs also occurred once.

The training score suggests overfitting. The same holdout was viewed during the initial experiment, so treat the final score as exploratory. A larger independent catalog would give a stronger estimate.

Call `POST /predict-category` with a JSON body such as

```json
{"description": "A creamy red lipstick with a long lasting finish"}
```

The response contains three categories with their estimated probabilities. The model only knows the categories in the snapshot. Small classes and similar product descriptions can make the held-out score unstable. The training workflow reports metrics on GitHub Actions.

## Search examples

```text
GET /search?q=lipstick&method=tfidf
GET /search?q=lipstick&method=embeddings
GET /products/{id}/similar?method=embeddings
```

Search results include product data and a relevance score. The embeddings method uses a model cached in the Docker image.

## Browsing the storefront

The home page supports category browsing, 12-product pages, and keyword or related search. Related search uses the embeddings method. When keyword search finds no matches, customers can retry the same phrase with related search.

The catalog endpoints also support direct use

```text
GET /categories
GET /products?page=1&limit=12
GET /products?category=beauty&page=1&limit=12
```

Paged product responses include `page`, `limit`, `total`, and `total_pages`. The unpaged endpoint remains available for existing clients.

Run the catalog tests with

```powershell
python -m unittest discover -s tests -p test_catalog_browsing.py
```
