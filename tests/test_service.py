import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.api.main import create_app
from src.data_processing.extractor import extract, read_flows
from src.ml.model_trainer import INDEX_FILE, ROOT, HostBehaviorModel

DEMO = ROOT / "examples" / "demo_flows.txt"
SEARCH = "/api/v1/find_similar"


class ServiceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.data = self.directory / "features.parquet"
        self.flows = self.directory / "flows.txt.gz"

    def test_gzip_aggregation_and_limit(self):
        with gzip.open(self.flows, "wt", encoding="utf-8") as stream:
            stream.write(
                "1,2,C1,N1,C2,N46,6,2,100\n2,4,c1,N2,C2,?,17,1,50\n3,0,C3,N1,C4,80,6,1,99\n"
            )
        extract(self.flows, self.data, max_rows=2)
        frame = pd.read_parquet(self.data)
        self.assertEqual(
            frame.iloc[0].tolist(), ["C1", 1, 1, 150, 3, 3, 0.5, 2, 1, 1, 1.0]
        )
        self.assertEqual(len(frame), 1)
        self.assertEqual(len(read_flows(self.flows, 0)), 2)

    def test_bad_rows_do_not_replace_features(self):
        self.data.write_bytes(b"previous")
        with gzip.open(self.flows, "wt", encoding="utf-8") as stream:
            stream.write(
                "short\n1,nan,C1,1,C2,80,6,2,3\n2,3,?,1,C2,80,6,1,5\n3,0,C1,1,C2,80,17,-1,88\n"
            )
        with self.assertRaises(ValueError):
            extract(self.flows, self.data)
        self.assertEqual(self.data.read_bytes(), b"previous")

    def test_single_host(self):
        model = HostBehaviorModel().fit(read_flows(DEMO, 1))
        self.assertEqual(
            model.find_similar_and_explain("C14909")["most_similar_hosts"], []
        )

    def test_ties_exclude_query_and_bound_count(self):
        row = read_flows(DEMO, 1)
        frame = pd.concat([row.assign(src_computer=f"C{i}") for i in range(7)])
        model = HostBehaviorModel().fit(frame)
        self.assertEqual(model.reference_df.cluster.nunique(), 1)
        matches = model.find_similar_and_explain("C2", 50)["most_similar_hosts"]
        self.assertEqual(
            [m["host_id"] for m in matches], ["C0", "C1", "C3", "C4", "C5", "C6"]
        )
        self.assertTrue(all(m["similarity_score"] == 1 for m in matches))

    def test_duplicate_ids_rejected(self):
        frame = read_flows(DEMO)
        frame.loc[1, "src_computer"] = " c14909 "
        with self.assertRaises(ValueError):
            HostBehaviorModel().fit(frame)

    def test_trained_index_round_trip_and_api(self):
        extract(DEMO, self.data, max_rows=6)
        model = HostBehaviorModel(self.data, self.directory).train_and_save()
        expected = model.find_similar_and_explain("C3083")
        self.assertEqual(len(expected["most_similar_hosts"]), 1)
        self.data.unlink()
        with TestClient(create_app(self.directory)) as api:
            self.assertEqual(api.get("/health").json()["source"], "trained")
            self.assertEqual(api.get("/api/v1/stats").json()["total_hosts"], 2)
            self.assertEqual(
                api.post(SEARCH, json={"host_id": " c3083 "}).json(), expected
            )

    def test_demo_search(self):
        with TestClient(create_app(self.directory)) as api:
            stats = api.get("/api/v1/stats").json()
            self.assertEqual(stats["source"], "demo")
            self.assertEqual(
                sum(stats["cluster_distribution"].values()), stats["total_hosts"]
            )
            response = api.post(SEARCH, json={"host_id": stats["example_host"]})
            self.assertEqual(response.status_code, 200)
            items = response.json()["most_similar_hosts"]
            scores = [item["similarity_score"] for item in items]
            self.assertEqual(len(items), 5)
            self.assertEqual(items[0]["host_id"], "C3083")
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertFalse((self.directory / INDEX_FILE).exists())

    def test_invalid_queries(self):
        with TestClient(create_app(self.directory)) as api:
            self.assertEqual(
                api.post(SEARCH, json={"host_id": "C0000"}).status_code, 404
            )
            for payload in [
                {"host_id": " "},
                {"host_id": "C528", "top_k": 0},
                {"host_id": "C528", "top_k": 51},
                {"host_id": "C528", "top_k": True},
            ]:
                with self.subTest(payload=payload):
                    self.assertEqual(api.post(SEARCH, json=payload).status_code, 422)

    def test_corrupt_or_legacy_index_is_not_demo(self):
        for name in ("host_reference.pkl", INDEX_FILE):
            with (
                self.subTest(name=name),
                self.assertLogs("src.api.main", level="ERROR"),
            ):
                (self.directory / name).write_bytes(b"invalid")
                with TestClient(create_app(self.directory)) as api:
                    self.assertEqual(api.get("/health").status_code, 503)
                    self.assertEqual(api.get("/api/v1/stats").status_code, 503)
                    self.assertEqual(
                        api.post(SEARCH, json={"host_id": "C528"}).status_code, 503
                    )

    def test_ui_search(self):
        with TestClient(create_app(self.directory)) as api:

            def send(method, url, **kwargs):
                return api.request(
                    method, "/api/v1/" + url.split("/")[-1], json=kwargs.get("json")
                )

            with patch("requests.request", side_effect=send):
                ui = AppTest.from_file(
                    str(ROOT / "web_app.py"), default_timeout=15
                ).run()
                self.assertEqual(api.get("/api/v1/history").json(), [])
                ui.number_input[0].set_value(2)
                ui.button[0].click().run()
                self.assertFalse(ui.exception)
                self.assertEqual(len(ui.table[0].value), 2)
                self.assertEqual(ui.table[0].value.iloc[0]["Хост"], "C3083")
                ui.toggle[0].set_value(True).run()
                self.assertFalse(ui.exception)
                self.assertEqual(len(api.get("/api/v1/history").json()), 1)

    def test_ui_api_offline(self):
        import requests

        with patch("requests.request", side_effect=requests.ConnectionError):
            ui = AppTest.from_file(str(ROOT / "web_app.py"), default_timeout=15).run()
            self.assertFalse(ui.exception)
            self.assertIn("Нет связи", ui.error[0].value)

    def test_invalid_training_preserves_index(self):
        extract(DEMO, self.data)
        model = HostBehaviorModel(self.data, self.directory).train_and_save()
        expected = model.index_path.read_bytes()
        bad = pd.read_parquet(self.data)
        bad.loc[0, "tcp_ratio"] = 2
        bad.to_parquet(self.data)
        with self.assertRaises(ValueError):
            model.train_and_save()
        self.assertEqual(model.index_path.read_bytes(), expected)
