import gzip
import hashlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.data_processing import lanl
from src.data_processing.extractor import read_flows
from src.ml.evaluation import clustering, temporal_check
from src.ml.model_trainer import FEATURES, ROOT, HostBehaviorModel, rank_scores
from src.prepare_lanl import build

DEMO = ROOT / "examples" / "demo_flows.txt"


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.archive = self.directory / "flows.txt.gz"

    def test_checked_download_and_reuse(self):
        payload = gzip.compress(DEMO.read_bytes())
        with (
            patch.object(lanl, "SHA256", hashlib.sha256(payload).hexdigest()),
            patch.object(lanl, "urlopen", return_value=io.BytesIO(payload)) as fetch,
        ):
            self.assertEqual(lanl.download(self.archive), self.archive)
            self.assertEqual(lanl.download(self.archive).read_bytes(), payload)
            fetch.assert_called_once()

    def test_mismatch_preserves_local_file(self):
        self.archive.write_bytes(b"custom")
        with self.assertRaises(ValueError):
            lanl.download(self.archive)
        self.assertEqual(self.archive.read_bytes(), b"custom")

    def test_incomplete_download_never_installed(self):
        with (
            patch.object(lanl, "urlopen", return_value=io.BytesIO(b"short")),
            self.assertRaises(ValueError),
        ):
            lanl.download(self.archive)
        self.assertFalse(list(self.directory.iterdir()))

    def test_week_boundaries_and_equivalent_aggregates(self):
        data = (
            "604800,2,C1,N1,C2,?,6,1,100\n"
            "604801,4,C1,N1,C2,N4,17,3,200\n"
            "1209600,6,C2,N1,C1,53,6,5,300\n"
            "1209601,8,C1,N1,C3,N4,6,7,400\n"
        )
        self.archive.write_bytes(gzip.compress(data.encode()))
        full, first, second = lanl.aggregate(self.archive)
        self.assertEqual(
            [x.flows_count.sum() for x in (full, first, second)], [4, 1, 2]
        )
        self.assertEqual(full.iloc[0].unique_dst_ports, 1)
        pd.testing.assert_frame_equal(
            full[read_flows(self.archive).columns], read_flows(self.archive)
        )
        with self.assertRaises(ValueError):
            build(full, first, second)

    def test_aggregate_demo_parity(self):
        self.archive.write_bytes(gzip.compress(DEMO.read_bytes()))
        full, _, _ = lanl.aggregate(self.archive)
        pd.testing.assert_frame_equal(
            full[FEATURES],
            read_flows(DEMO)
            .sort_values("src_computer")
            .reset_index(drop=True)[FEATURES],
        )

    def test_temporal_check_repeatable(self):
        table = read_flows(DEMO)
        report = temporal_check(table, table)
        self.assertEqual(report, temporal_check(table, table))
        self.assertEqual(report["model"]["overlap"], 1)
        self.assertLess(report["model"]["distance"], report["random"]["distance"])
        self.assertEqual(len(clustering(table)["scores"]), 9)

    def test_score_distinguishes_length_and_preserves_identity(self):
        q = np.ones((1, 6))
        scores = rank_scores(q, np.array([q[0], 2 * q[0], 3 * q[0]]))[0]
        np.testing.assert_allclose(scores, [1, 0.5, 1 / 3])

    def test_analytics_and_plot(self):
        with TestClient(create_app(self.directory)) as api:
            response = api.get("/api/v1/analytics").json()
            self.assertEqual(sum(r["count"] for r in response["clusters"]), 12)
            self.assertEqual(
                response["total_bytes"], int(read_flows(DEMO).total_bytes.sum())
            )
            first = api.get("/api/v1/points?limit=3").json()
            self.assertEqual(first, api.get("/api/v1/points?limit=3").json())
            self.assertEqual(len(first["points"]), 3)
            subset = api.get("/api/v1/points?cluster=2").json()
            self.assertTrue(all(x["cluster"] == 2 for x in subset["points"]))
            self.assertEqual(api.get("/api/v1/points?limit=99999").status_code, 422)

    def test_metadata_survives_reload(self):
        table = read_flows(DEMO)
        table.attrs["nta"] = {"name": "Test", "rows": 31}
        table.to_parquet(self.directory / "input.parquet", index=False)
        model = HostBehaviorModel(self.directory / "input.parquet", self.directory)
        model.train_and_save()
        with TestClient(create_app(self.directory)) as api:
            self.assertEqual(
                api.get("/api/v1/analytics").json()["dataset"], table.attrs["nta"]
            )
            row = api.post(
                "/api/v1/find_similar", json={"host_id": "C14909", "top_k": 1}
            ).json()["most_similar_hosts"][0]
            self.assertEqual(len(row["comparison"]), 9)
            self.assertIn("пакетов", row["reason"])
            self.assertGreaterEqual(row["similarity_score"], 0)
