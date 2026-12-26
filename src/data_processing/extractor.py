"""Потоковое чтение LANL flows и агрегация по компьютеру-источнику."""

import argparse
import csv
import gzip
import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURES_PATH = ROOT / "data" / "host_features.parquet"
DEFAULT_LIMIT = 3_000_000
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class HostStats:
    hosts: set[str] = field(default_factory=set)
    ports: set[str] = field(default_factory=set)
    byte_count: int = 0
    packets: int = 0
    duration: float = 0
    tcp: int = 0
    flows: int = 0
    hours: Counter = field(default_factory=Counter)


def read_flows(
    path: Path, max_rows: int = DEFAULT_LIMIT, *, max_hosts=None, strict_limit=False
) -> pd.DataFrame:
    """Лимит учитывает все прочитанные записи. Ноль означает весь файл."""
    if max_rows < 0:
        raise ValueError("Лимит строк должен быть неотрицательным.")
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    stats = defaultdict(HostStats)
    count = skipped = 0
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        for row in islice(reader, max_rows or None):
            if len(row) != 9:
                skipped += 1
                continue
            time, duration, src, _, dst, port, proto, packets, size = row
            src, dst, port = src.strip().upper(), dst.strip().upper(), port.strip()
            if src in ("", "?") or dst in ("", "?"):
                skipped += 1
                continue
            try:
                time = int(time)
                duration = float(duration)
                proto, packets, size = int(proto), int(packets), int(size)
            except ValueError:
                skipped += 1
                continue
            if (
                time < 0
                or len(src) > 128
                or not math.isfinite(duration)
                or duration < 0
                or not 0 <= proto <= 255
                or packets < 0
                or size < 0
            ):
                skipped += 1
                continue

            if max_hosts and len(stats) >= max_hosts and src not in stats:
                raise ValueError(f"Допустимо не более {max_hosts} хостов.")
            host = stats[src]
            host.hours[max(0, time - 1) // 3600] += 1
            host.hosts.add(dst)
            # У некоторых протоколов нет порта. Имена вида N46 допустимы.
            if port not in ("", "?"):
                host.ports.add(port)
            host.byte_count += size
            host.packets += packets
            host.duration += duration
            host.tcp += proto == 6
            host.flows += 1
            count += 1
            if count % 500_000 == 0:
                logger.info("Обработано записей %d", count)

        if strict_limit and next(reader, None) is not None:
            raise ValueError(f"Допустимо не более {max_rows} строк.")

    if not stats:
        raise ValueError(f"В {path} нет корректных записей LANL flows (9 полей).")
    logger.info("Принято %d, пропущено %d, хостов %d", count, skipped, len(stats))
    frame = pd.DataFrame(
        [
            {
                "src_computer": src,
                "unique_dst_hosts": len(s.hosts),
                "unique_dst_ports": len(s.ports),
                "total_bytes": s.byte_count,
                "total_packets": s.packets,
                "avg_duration": s.duration / s.flows,
                "tcp_ratio": s.tcp / s.flows,
                "flows_count": s.flows,
                "active_hours": len(s.hours),
                "active_days": len({hour // 24 for hour in s.hours}),
                "peak_share": max(s.hours.values()) / s.flows,
            }
            for src, s in stats.items()
        ]
    )
    frame.attrs["nta"] = {"rows": count, "skipped": skipped}
    return frame


def extract(data_path=None, output_path=FEATURES_PATH, max_rows=DEFAULT_LIMIT):
    if data_path is None:
        data_path = ROOT / "flows.txt.gz"
        if not data_path.exists():
            data_path = ROOT / "data" / "flows.txt.gz"
    if not Path(data_path).is_file():
        raise FileNotFoundError(f"Нет файла {data_path}. Укажите путь через --input.")
    frame = read_flows(data_path, max_rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        frame.to_parquet(temp, index=False)
        temp.replace(output_path)
    finally:
        temp.unlink(missing_ok=True)
    logger.info("Признаки записаны в %s", output_path)
    return frame


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Путь к .txt или .txt.gz")
    parser.add_argument(
        "--max-rows", type=int, default=DEFAULT_LIMIT, help="0 для всего файла"
    )
    args = parser.parse_args()
    try:
        extract(args.input, max_rows=args.max_rows)
    except (OSError, EOFError, ValueError, csv.Error) as error:
        parser.error(str(error))
