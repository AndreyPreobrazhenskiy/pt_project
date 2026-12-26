"""Сборка снимка до переключения всех запросов на новую выборку."""

import csv
import gzip
import io
import logging
import re
import zlib
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from fastapi import HTTPException

from src.data_processing.extractor import read_flows
from src.ml.analytics import Diagnostics, overview
from src.ml.evaluation import clustering
from src.ml.model_trainer import ROOT, HostBehaviorModel

LOG = logging.getLogger("uvicorn.error")
MAX_UPLOAD = 32 * 1024**2
MAX_EXPANDED = 96 * 1024**2


class Snapshot:
    def __init__(self, model, source):
        self.model = model
        self.summary = overview(model)
        self.diagnostics = Diagnostics(model)
        counts = model.reference_df.cluster.value_counts().sort_index()
        ids = model.reference_df.index
        example = (
            "C528"
            if source == "trained" and "C528" in ids
            else "C14909"
            if "C14909" in ids
            else str(ids[0])
        )
        digest = sha256(
            pd.util.hash_pandas_object(model.reference_df).values.tobytes()
        ).hexdigest()
        self.key = source + "-" + digest[:20]
        self.stats = {
            "total_hosts": len(ids),
            "num_clusters": len(counts),
            "cluster_distribution": {str(k): int(v) for k, v in counts.items()},
            "example_host": example,
            "source": source,
            "dataset_id": self.key,
            "feature_count": len(model.features),
        }
        LOG.info(
            "Индекс %s, хостов %d, признаков %d", source, len(ids), len(model.features)
        )

    @classmethod
    def default(cls, directory):
        model = HostBehaviorModel(models_dir=directory)
        if model.index_path.exists():
            return cls(model.load(), "trained")
        if (directory / "host_reference.pkl").exists():
            raise ValueError("Обнаружена старая модель. Пересоберите индекс.")
        frame = read_flows(ROOT / "examples" / "demo_flows.txt")
        frame.attrs["nta"].update(name="Демо", clustering=clustering(frame))
        return cls(model.fit(frame), "demo")

    @classmethod
    def restore(cls, data):
        frame = pd.read_parquet(io.BytesIO(data))
        return cls(HostBehaviorModel().load_frame(frame), "custom")


def prepare_upload(payload):
    try:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "flows.txt"
            if payload.startswith(b"\x1f\x8b"):
                with (
                    gzip.GzipFile(fileobj=io.BytesIO(payload)) as source,
                    path.open("wb") as target,
                ):
                    while chunk := source.read(1024**2):
                        if target.tell() + len(chunk) > MAX_EXPANDED:
                            raise HTTPException(
                                413, "После распаковки допустимо до 96 МиБ."
                            )
                        target.write(chunk)
            else:
                path.write_bytes(payload)
            frame = read_flows(path, 500_000, max_hosts=20_000, strict_limit=True)
        if len(frame) < 2:
            raise HTTPException(
                422, "Для поиска нужны как минимум два разных хоста-источника."
            )
        if (
            frame.src_computer.isin([".", ".."]).any()
            or not frame.src_computer.str.fullmatch(
                r"[\w.:@-]{1,128}", flags=re.UNICODE
            ).all()
        ):
            raise HTTPException(
                422, "Недопустимый ID. Используйте буквы, цифры и символы . : @ _ -"
            )
        if any(
            sum(map(int, frame[k])) > 2**63 - 1
            for k in ("total_bytes", "total_packets")
        ):
            raise HTTPException(
                422, "Суммарные счётчики превышают допустимый диапазон."
            )
        frame.attrs["nta"].update(name="Свои данные", clustering=clustering(frame))
        snapshot = Snapshot(HostBehaviorModel().fit(frame), "custom")
        return snapshot, snapshot.model.reference_df.reset_index().to_parquet(
            index=False
        )
    except (
        ValueError,
        TypeError,
        OverflowError,
        csv.Error,
        gzip.BadGzipFile,
        EOFError,
        zlib.error,
    ) as error:
        LOG.warning("Отклонена загрузка, тип ошибки %s", type(error).__name__)
        detail = "Проверьте формат LANL, кодировку UTF-8 и целостность архива."
        if str(error).startswith("Допустимо не более"):
            detail = str(error)
        raise HTTPException(422, detail) from error
