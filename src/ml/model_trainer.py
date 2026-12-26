"""Обучение KMeans и поиск по профилям сетевой активности."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
INDEX_FILE = "host_index_v1.parquet"
FEATURES = [
    "unique_dst_hosts",
    "unique_dst_ports",
    "total_bytes",
    "total_packets",
    "avg_duration",
    "tcp_ratio",
]


TIME_FEATURES = ["active_hours", "active_days", "peak_share"]

FEATURE_NAMES = (
    "число адресатов",
    "число портов назначения",
    "объём данных",
    "число пакетов",
    "средняя длительность",
    "доля TCP",
    "часов с активностью",
    "дней с активностью",
    "доля потоков в пиковый час",
)


def feature_keys(table):
    if any(key in table for key in TIME_FEATURES):
        if not all(key in table for key in TIME_FEATURES):
            raise ValueError("Временные признаки заполнены не полностью.")
        return FEATURES + TIME_FEATURES
    return FEATURES


def transform(table):
    keys = feature_keys(table)
    ratios = [key in ("tcp_ratio", "peak_share") for key in keys]
    x = table[keys].to_numpy(dtype=float, copy=True)
    if not np.isfinite(x).all() or (x < 0).any() or (x[:, ratios] > 1).any():
        raise ValueError("Некорректные признаки. Проверьте числа и доли.")
    counts = np.logical_not(ratios)
    x[:, counts] = np.log1p(x[:, counts])
    return x


def rank_scores(queries, candidates):
    # Ровно единица для совпадающих профилей, 0,5 для отклонения RMS в одну сигму.
    distances = euclidean_distances(queries, candidates)
    distances[distances < 1e-6] = 0
    return 1.0 / (1.0 + distances / np.sqrt(queries.shape[1]))


def formatted(i, value):
    if i in (5, 8):
        return f"{value:.2%}"
    if i == 4:
        return f"{value:.3f} с"
    return f"{int(value):,}".replace(",", " ")


def explain(query, other, vector, neighbor):
    """Показываем совпадения и главный источник расстояния, не приписывая роли."""
    differences = np.abs(vector - neighbor)
    comparison = []
    for i, key in enumerate(feature_keys(query)):
        comparison.append(
            {
                "name": FEATURE_NAMES[i],
                "query": formatted(i, query[key]),
                "neighbor": formatted(i, other[key]),
                "gap": round(float(differences[i]), 5),
            }
        )
    if not differences.any():
        return (
            "Все признаки совпадают. По этим данным хосты неразличимы.",
            comparison,
        )
    closest = int(differences.argmin())
    farthest = int(differences.argmax())
    near, far = comparison[closest], comparison[farthest]
    if differences[closest] == 0:
        lead = f"Совпадает признак «{near['name']}» ({near['query']})."
    else:
        lead = f"Ближе всего признак «{near['name']}» ({near['query']} и {near['neighbor']})."
    if np.ptp(differences) < 1e-10:
        return (
            "По всем признакам одинаковый разрыв после масштабирования.",
            comparison,
        )
    share = differences[farthest] ** 2 / (differences @ differences)
    reason = (
        f"{lead} Наибольший разрыв по признаку «{far['name']}» "
        f"({far['query']} и {far['neighbor']}). На него приходится {share:.0%} квадрата расстояния."
    )
    return reason, comparison


class HostBehaviorModel:
    def __init__(
        self, data_path=ROOT / "data" / "host_features.parquet", models_dir=MODEL_DIR
    ):
        self.data_path = Path(data_path)
        self.index_path = Path(models_dir) / INDEX_FILE

    def _build(self, frame: pd.DataFrame, *, train: bool):
        self.metadata = frame.attrs.get("nta", {})
        self.features = feature_keys(frame)
        columns = ["src_computer", *self.features]
        if "flows_count" in frame:
            columns.append("flows_count")
        if not train:
            columns.append("cluster")
        missing = set(columns) - set(frame.columns)
        if missing or frame.empty:
            raise ValueError(
                f"Пустая таблица или отсутствуют столбцы {sorted(missing)}"
            )
        frame = frame[columns].copy()
        ids = frame["src_computer"].astype("string").str.strip().str.upper()
        if ids.isna().any() or ids.isin(["", "?"]).any() or ids.duplicated().any():
            raise ValueError("ID хостов должны быть заполнены и уникальны.")
        frame["src_computer"] = ids
        frame = frame.set_index("src_computer").sort_index()
        frame[self.features] = frame[self.features].apply(pd.to_numeric, errors="raise")
        scaled = StandardScaler().fit_transform(transform(frame))
        if train:
            k = min(6, len(np.unique(scaled, axis=0)))
            with threadpool_limits(limits=1):
                frame["cluster"] = KMeans(
                    n_clusters=k, random_state=42, n_init=10
                ).fit_predict(scaled)
        elif not frame["cluster"].isin(range(6)).all():
            raise ValueError("Некорректные номера кластеров.")

        self.vectors = scaled
        self.reference_df = frame
        self.host_ids = frame.index.to_numpy()
        return self

    def fit(self, frame):
        return self._build(frame, train=True)

    def train_and_save(self):
        self.fit(pd.read_parquet(self.data_path))
        # Сохраняем единый снимок. Прерывание записи не портит рабочий индекс.
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.index_path.parent, delete=False) as file:
            temp = Path(file.name)
        try:
            self.reference_df.reset_index().to_parquet(temp, index=False)
            temp.replace(self.index_path)
        finally:
            temp.unlink(missing_ok=True)
        return self

    def load_frame(self, frame):
        return self._build(frame, train=False)

    def load(self):
        return self.load_frame(pd.read_parquet(self.index_path))

    def find_similar_and_explain(self, query_host_id: str, top_k: int = 5):
        if not 1 <= top_k <= 50:
            raise ValueError("Количество результатов должно быть от 1 до 50.")
        host = query_host_id.strip().upper()
        idx = self.reference_df.index.get_loc(host)
        query = self.reference_df.iloc[idx]
        scores = rank_scores(self.vectors[[idx]], self.vectors)[0]
        scores[idx] = -np.inf
        # До сортировки таблица уже упорядочена по ID.
        order = np.argsort(-scores, kind="stable")[: min(top_k, len(scores) - 1)]
        matches = []
        for other_idx in order:
            other = self.reference_df.iloc[other_idx]
            reason, comparison = explain(
                query, other, self.vectors[idx], self.vectors[other_idx]
            )
            matches.append(
                {
                    "host_id": str(self.host_ids[other_idx]),
                    "similarity_score": round(float(scores[other_idx]), 6),
                    "cluster": int(other.cluster),
                    "reason": reason,
                    "comparison": comparison,
                }
            )
        return {
            "query_host": host,
            "query_cluster": int(query.cluster),
            "most_similar_hosts": matches,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        model = HostBehaviorModel().train_and_save()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("Индекс сохранён в", model.index_path)
    print(model.reference_df["cluster"].value_counts().sort_index())
