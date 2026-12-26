import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from src.api.main import create_app


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.api = stack.enter_context(TestClient(create_app(Path(directory.name))))

    def test_docs_use_scalar(self):
        response = self.api.get(self.api.get("/").json()["docs"])
        self.assertEqual(response.status_code, 200)
        self.assertIn("Scalar.createApiReference", response.text)
        self.assertIn("/openapi.json", response.text)
        self.assertNotIn("SwaggerUIBundle", response.text)

    def test_documented_example_works(self):
        spec = self.api.get("/openapi.json").json()
        self.assertNotIn("/docs", spec["paths"])
        path = "/api/v1/find_similar"
        operation = spec["paths"][path]["post"]
        self.assertEqual(operation["tags"], ["Хосты"])
        self.assertTrue({"200", "404", "422", "503"} <= operation["responses"].keys())
        example = spec["components"]["schemas"]["HostRequest"]["examples"][0]
        response = self.api.post(path, json=example)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["query_host"], example["host_id"])
        self.assertEqual(len(response.json()["most_similar_hosts"]), example["top_k"])
