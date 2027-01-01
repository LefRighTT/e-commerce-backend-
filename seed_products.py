import getpass
import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def call(method, url, data=None, token=None):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("User-Agent", "Mozilla/5.0")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=90) as res:
        return json.loads(res.read())


email = input("Admin email: ").strip()
password = getpass.getpass("Password: ")
token = call("POST", BASE + "/login", {"email": email, "password": password})["access_token"]

existing = {p["name"] for p in call("GET", BASE + "/products")["products"]}
source = call("GET", "https://dummyjson.com/products?limit=200")["products"]

created = 0
for item in source:
    name = item["title"]
    if name in existing:
        continue
    payload = {
        "name": name,
        "description": item["description"],
        "price": float(item["price"]),
        "stock": int(item.get("stock", 10)),
        "category": item["category"],
        "image_url": item.get("thumbnail"),
    }
    try:
        call("POST", BASE + "/products", payload, token)
        created += 1
    except urllib.error.HTTPError as e:
        print("Failed:", name, e.code, e.read().decode()[:200])

print(f"Created {created} products")
