import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.storage import Store
from src.data_processing.extractor import read_flows
from src.ml.evaluation import clustering, temporal_check
from src.ml.model_trainer import ROOT, TIME_FEATURES, HostBehaviorModel

UPLOAD = "/api/v1/datasets/upload"
ACTIVATE = "/api/v1/datasets/activate"
HISTORY = "/api/v1/history"
STATS = "/api/v1/stats"
SEARCH = "/api/v1/find_similar"
DEMO = ROOT / "examples" / "demo_flows.txt"
FLOW = b"""1,1,pc01,123,a,80,6,3,200
3600,1,pc01,123,b,80,6,3,200
3601,1,pc01,123,b,80,6,3,200
86400,1,pc02,123,c,80,6,3,200
86401,1,pc02,123,c,80,6,3,200
"""
HEADER = {"Content-Type": "application/octet-stream"}


class UpdateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def test_hours_days_and_scores(self):
        data = self.directory / "flows.csv"
        data.write_bytes(FLOW)
        table = read_flows(data)
        self.assertEqual(table.active_hours.tolist(), [2, 2])
        self.assertEqual(table.active_days.tolist(), [1, 2])
        self.assertEqual(table.peak_share.tolist(), [2 / 3, 0.5])
        with self.assertRaises(ValueError):
            read_flows(data, 4, strict_limit=True)
        with self.assertRaises(ValueError):
            read_flows(data, max_hosts=1)
        table.loc[0, "peak_share"] = 1.1
        with self.assertRaises(ValueError):
            HostBehaviorModel().fit(table)

    def test_reports(self):
        frame = read_flows(DEMO)
        report = temporal_check(frame, frame)
        self.assertEqual(report["extended"]["model"]["overlap"], 1)
        self.assertEqual(report["baseline"]["overlap"], 1)
        self.assertEqual(
            [x["method"] for x in clustering(frame)["methods"]],
            ["KMeans", "MiniBatchKMeans", "GaussianMixture"],
        )

    def test_old_six_feature_model_still_works(self):
        frame = read_flows(DEMO).drop(columns=[*TIME_FEATURES, "flows_count"])
        path = self.directory / "features.parquet"
        frame.to_parquet(path)
        HostBehaviorModel(path, self.directory).train_and_save()
        with TestClient(create_app(self.directory)) as api:
            self.assertEqual(api.get(STATS).json()["feature_count"], 6)
            data = api.get("/api/v1/hosts/c3083").json()
            self.assertIsNone(data["flows_count"])
            self.assertEqual(len(data["features"]), 6)
            self.assertEqual(api.get("/openapi.json").status_code, 200)

    def test_anomalies_profile_and_filter(self):
        with TestClient(create_app(self.directory)) as api:
            scores = api.get("/api/v1/anomalies?only_flagged=false").json()
            self.assertEqual(len(scores["items"]), 12)
            self.assertIsNotNone(scores["threshold"])
            values = [r["score"] for r in scores["items"]]
            self.assertEqual(values, sorted(values, reverse=True))
            flagged = api.get("/api/v1/anomalies").json()
            self.assertEqual(
                len(flagged["items"]),
                sum(score > scores["threshold"] for score in values),
            )
            row = scores["items"][0]
            card = api.get("/api/v1/hosts/" + row["host_id"].lower()).json()
            self.assertEqual(card["score"], row["score"])
            self.assertEqual(len(card["features"]), 9)
            self.assertTrue(all(0 <= f["percentile"] <= 1 for f in card["features"]))
            self.assertEqual(api.get("/api/v1/hosts/absent").status_code, 404)
            result = api.get(
                "/api/v1/anomalies",
                params={"only_flagged": False, "cluster": row["cluster"]},
            ).json()
            self.assertEqual(result["total"], card["cluster_size"])
            self.assertTrue(
                all(item["cluster"] == card["cluster"] for item in result["items"])
            )

    def test_upload_and_switch_survive_restart_with_separate_history(self):
        with TestClient(create_app(self.directory)) as api:
            original = api.get(STATS).json()
            self.assertEqual(original["source"], "demo")
            self.assertEqual(api.post(ACTIVATE + "?source=custom").status_code, 404)
            api.post(SEARCH + "?record=false", json={"host_id": "C14909"})
            api.post(SEARCH, json={"host_id": "absent"})
            self.assertEqual(api.get(HISTORY).json(), [])
            api.post(SEARCH, json={"host_id": "C14909"})
            self.assertEqual(api.get(HISTORY).json()[0]["nearest"], "C3083")
            self.assertEqual(
                api.get("/openapi.json").json()["components"]["schemas"]["HostRequest"][
                    "examples"
                ][0]["host_id"],
                "C14909",
            )
            response = api.post(UPLOAD, content=gzip.compress(FLOW), headers=HEADER)
            self.assertEqual(response.status_code, 200, response.text)
            current = response.json()
            self.assertEqual(current["total_hosts"], 2)
            self.assertEqual(current["source"], "custom")
            self.assertIsNone(api.get("/api/v1/anomalies").json()["threshold"])
            self.assertEqual(api.get(HISTORY).json(), [])
            spec = api.get("/openapi.json").json()
            self.assertEqual(
                spec["paths"][STATS]["get"]["responses"]["200"]["content"][
                    "application/json"
                ]["example"],
                current,
            )
            query = spec["components"]["schemas"]["HostRequest"]["examples"][0]
            self.assertEqual(query, {"host_id": "PC01", "top_k": 1})
            self.assertEqual(
                api.post(SEARCH, json=query).json()["most_similar_hosts"][0]["host_id"],
                "PC02",
            )
        with TestClient(create_app(self.directory)) as api:
            self.assertEqual(api.get(STATS).json(), current)
            self.assertEqual(api.get(HISTORY).json()[0]["host_id"], "PC01")
            self.assertEqual(api.delete(HISTORY).json()["deleted"], 1)
            self.assertEqual(api.get(HISTORY).json(), [])
            self.assertEqual(api.post(ACTIVATE + "?source=default").json(), original)
            self.assertEqual(len(api.get(HISTORY).json()), 1)
        with TestClient(create_app(self.directory)) as api:
            self.assertEqual(api.get(STATS).json(), original)
            self.assertEqual(api.post(ACTIVATE + "?source=custom").json(), current)

    def test_invalid_upload_keeps_last_index(self):
        with TestClient(create_app(self.directory)) as api:
            saved = api.post(UPLOAD, content=FLOW, headers=HEADER).json()
            self.assertEqual(saved["source"], "custom")
            self.assertEqual(
                api.post(
                    UPLOAD, content=FLOW, headers={"Content-Type": "text/plain"}
                ).status_code,
                415,
            )
            for invalid in [
                b"oops",
                b"",
                FLOW.splitlines()[0],
                gzip.compress(FLOW)[:-3],
                FLOW.replace(b"pc02", b"aa/bb"),
            ]:
                with self.subTest(data=invalid):
                    self.assertEqual(
                        api.post(UPLOAD, content=invalid, headers=HEADER).status_code,
                        422,
                    )
            with patch("src.api.main.MAX_UPLOAD", 10):
                self.assertEqual(
                    api.post(UPLOAD, content=FLOW, headers=HEADER).status_code, 413
                )
            with patch("src.api.datasets.MAX_EXPANDED", 10):
                self.assertEqual(
                    api.post(
                        UPLOAD, content=gzip.compress(FLOW), headers=HEADER
                    ).status_code,
                    413,
                )
            self.assertEqual(api.get(STATS).json(), saved)

    def test_history_pruned_and_parameterized(self):
        store = Store(self.directory / "history.db")
        for i in range(502):
            store.record("a", {"query_host": f"C'{i}", "most_similar_hosts": []}, 2)
        entries = store.history("a", 1000)
        self.assertEqual(len(entries), 500)
        self.assertEqual(entries[-1].host_id, "C'2")
        self.assertEqual(store.clear("b"), 0)
        self.assertEqual(store.clear("a"), 500)
