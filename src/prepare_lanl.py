"""Получение архива, проверка поиска по времени и обучение на всех потоках."""

import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.data_processing.extractor import FEATURES_PATH
from src.data_processing.lanl import SHA256, aggregate, download
from src.ml.evaluation import clustering, temporal_check
from src.ml.model_trainer import HostBehaviorModel

LOG = logging.getLogger(__name__)


def build(full, first, second):
    total = int(full.flows_count.sum())
    if total != 129_977_412:
        raise ValueError(
            f"Вместо 129 977 412 потоков получено {total}. Рабочий индекс не изменён."
        )
    LOG.info("Расчёт качества для %d хостов", len(full))
    full.attrs["nta"] = {
        "name": "LANL Cyber1",
        "sha256": SHA256,
        "rows": total,
        "week_rows": [int(first.flows_count.sum()), int(second.flows_count.sum())],
        "clustering": clustering(full),
        "temporal": temporal_check(first, second),
    }
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=FEATURES_PATH.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        full.to_parquet(tmp, index=False)
        model = HostBehaviorModel(data_path=tmp).train_and_save()
        tmp.replace(FEATURES_PATH)
    finally:
        tmp.unlink(missing_ok=True)
    LOG.info(
        "Готово. Потоков %d, хостов %d, индекс %s",
        total,
        len(model.host_ids),
        model.index_path,
    )
    return model


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    archive = download()
    LOG.info("Архив проверен. Идёт агрегация всего файла, это займёт несколько минут.")
    build(*aggregate(archive))


if __name__ == "__main__":
    main()
