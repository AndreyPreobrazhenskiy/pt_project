"""Полная обработка фиксированного выпуска LANL Cyber1, включая две контрольные недели."""

import hashlib
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import duckdb

from src.data_processing.extractor import ROOT

URL = "https://lanl.ma.ic.ac.uk/data/cyber1/flows.txt.gz"
SHA256 = "63998b3abfe7e411aa92c0e903b5b7dbb8aafe882874041f9111fe53e3ff98d5"
ARCHIVE = ROOT / "data" / "flows.txt.gz"
LOG = logging.getLogger(__name__)


def download(path: Path = ARCHIVE) -> Path:
    """Существующий архив проверяется и никогда не перезаписывается."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != SHA256:
            raise ValueError(
                f"{path} отличается от выпуска LANL. Переместите свой файл или используйте обычный экстрактор с --input."
            )
        return path
    LOG.info("Загрузка архива LANL (1,1 ГБ) с %s", URL)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        sha = hashlib.sha256()
        with urlopen(URL, timeout=90) as response, temp.open("wb") as out:
            for i, block in enumerate(iter(lambda: response.read(1024**2), b""), 1):
                out.write(block)
                sha.update(block)
                if i % 100 == 0:
                    LOG.info("Получено %d МиБ", i)
        if sha.hexdigest() != SHA256:
            raise ValueError("Загруженный архив не прошёл проверку SHA-256.")
        temp.replace(path)
        return path
    finally:
        temp.unlink(missing_ok=True)


FLOWS = """
WITH flows AS (
    SELECT upper(trim(src)) AS host, upper(trim(dst)) AS target,
           nullif(trim(port), '') AS dst_port, time_s, duration, packets, bytes_n, proto,
           CASE WHEN time_s <= 7 * 86400 THEN 1 WHEN time_s <= 14 * 86400 THEN 2 ELSE 3 END AS half
    FROM read_csv(?, header=false, auto_detect=false, delim=',', nullstr='?',
        compression='gzip', columns={'time_s':'BIGINT','duration':'DOUBLE',
        'src':'VARCHAR','src_port':'VARCHAR','dst':'VARCHAR','port':'VARCHAR',
        'proto':'INTEGER','packets':'BIGINT','bytes_n':'BIGINT'})
    WHERE trim(src) <> '' AND trim(dst) <> '' AND proto BETWEEN 0 AND 255
      AND packets >= 0 AND bytes_n >= 0 AND duration >= 0 AND isfinite(duration)
      AND time_s >= 0
)
"""

SQL = (
    FLOWS
    + """
SELECT host AS src_computer, coalesce(half,0) AS period,
       count(DISTINCT target) AS unique_dst_hosts, count(DISTINCT dst_port) AS unique_dst_ports,
       sum(bytes_n)::BIGINT AS total_bytes, sum(packets)::BIGINT AS total_packets,
       avg(duration) AS avg_duration, avg((proto=6)::INT) AS tcp_ratio,
       count(*) AS flows_count, max(time_s) AS last_second
FROM flows GROUP BY GROUPING SETS ((host),(host,half)) ORDER BY period, host
"""
)


# Сначала считаем число потоков в каждом отдельном часе. Окна
# (0, 3600], (3600, 7200] и т.д. согласованы с границами недель.
HOURLY = (
    FLOWS
    + """
, buckets AS (
    SELECT host, half, greatest(time_s - 1, 0) // 3600 AS hour_id, count(*) AS n
    FROM flows GROUP BY host, half, hour_id
)
SELECT host AS src_computer, coalesce(half,0) AS period,
       count(*) AS active_hours, count(DISTINCT hour_id // 24) AS active_days,
       max(n) / sum(n) AS peak_share, sum(n)::BIGINT AS checked_flows
FROM buckets GROUP BY GROUPING SETS ((host),(host,half)) ORDER BY period, host
"""
)


def aggregate(path: Path):
    with duckdb.connect(config={"threads": 2, "memory_limit": "1200MB"}) as db:
        db.execute("SET preserve_insertion_order = false")
        db.execute("SET temp_directory = ?", [str(path.parent / ".duckdb_tmp")])
        result = db.execute(SQL, [str(path)]).df()
        LOG.info("Расчёт активности по часам")
        hours = db.execute(HOURLY, [str(path)]).df()
    if result.empty:
        raise ValueError("В архиве отсутствуют корректные потоки.")
    result = result.merge(
        hours, on=["src_computer", "period"], how="outer", validate="one_to_one"
    )
    if not result.flows_count.eq(result.pop("checked_flows")).all():
        raise ValueError("Число потоков не совпало при повторном чтении.")
    return [
        result[result.period == p].drop(columns="period").reset_index(drop=True)
        for p in (0, 1, 2)
    ]
