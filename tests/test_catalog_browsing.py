import os
import unittest
from unittest.mock import patch

os.environ.setdefault("DB_NAME", "catalog_test")

from app.routers import products


class Cursor:
    def __init__(self, rows):
        self.rows = list(rows)

    def sort(self, field, direction):
        self.rows.sort(key=lambda row: row[field], reverse=direction < 0)
        return self

    def skip(self, count):
        self.rows = self.rows[count:]
        return self

    def limit(self, count):
        self.rows = self.rows[:count]
        return self

    def __aiter__(self):
        async def iterate():
            for row in self.rows:
                yield row
        return iterate()


class Collection:
    def __init__(self):
        self.rows = [
            {"_id": "3", "name": "C", "category": "beauty"},
            {"_id": "1", "name": "A", "category": "beauty"},
            {"_id": "2", "name": "B", "category": "home"},
        ]

    async def distinct(self, field):
        return list({row[field] for row in self.rows})

    def find(self, query):
        return Cursor(row.copy() for row in self.rows if all(row.get(k) == v for k, v in query.items()))

    async def count_documents(self, query):
        return len(self.find(query).rows)


class CatalogBrowsingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db_patch = patch.object(products, "db", {"products": Collection()})
        self.db_patch.start()
        self.addCleanup(self.db_patch.stop)

    async def test_categories_are_sorted(self):
        self.assertEqual(await products.get_categories(), {"categories": ["beauty", "home"]})

    async def test_filtered_pages_have_stable_order_and_totals(self):
        result = await products.get_products(
            category="beauty", min_price=None, max_price=None, search=None, page=2, limit=1
        )
        self.assertEqual([p["_id"] for p in result["products"]], ["3"])
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["total_pages"], 2)
        self.assertEqual(result["page"], 2)

    async def test_empty_category_has_one_empty_page(self):
        result = await products.get_products(
            category="missing", min_price=None, max_price=None, search=None, page=1, limit=12
        )
        self.assertEqual(result["products"], [])
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["total_pages"], 1)


if __name__ == "__main__":
    unittest.main()
