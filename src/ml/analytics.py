"""Агрегаты для панели. Пересчитываются один раз при загрузке индекса."""

from typing import Any

import numpy as np
from pydantic import BaseModel

from src.ml.model_trainer import FEATURE_NAMES, formatted


class ClusterSummary(BaseModel):
    cluster: int
    count: int
    total_bytes: int
    median: dict[str, float]


class Overview(BaseModel):
    total_bytes: int
    total_packets: int
    clusters: list[ClusterSummary]
    dataset: dict[str, Any]


def overview(model) -> Overview:
    table = model.reference_df
    groups = []
    for cluster, rows in table.groupby("cluster", sort=True):
        groups.append(
            ClusterSummary(
                cluster=int(cluster),
                count=len(rows),
                total_bytes=int(rows.total_bytes.sum()),
                median=rows[model.features].median().to_dict(),
            )
        )
    return Overview(
        total_bytes=int(table.total_bytes.sum()),
        total_packets=int(table.total_packets.sum()),
        clusters=groups,
        dataset=model.metadata,
    )


class Point(BaseModel):
    host_id: str
    cluster: int
    unique_dst_hosts: int
    unique_dst_ports: int
    total_bytes: int
    total_packets: int
    avg_duration: float
    tcp_ratio: float
    active_hours: int | None = None
    active_days: int | None = None
    peak_share: float | None = None


class Cloud(BaseModel):
    total: int
    points: list[Point]


def cloud(model, cluster: int | None, limit: int) -> Cloud:
    table = model.reference_df
    if cluster is not None:
        table = table[table.cluster == cluster]
    total = len(table)
    if total > limit:
        rng = np.random.default_rng(42)
        table = table.iloc[np.sort(rng.choice(total, limit, replace=False))]
    rows = table.rename_axis("host_id").reset_index().to_dict("records")
    return Cloud(total=total, points=rows)


class Outlier(BaseModel):
    host_id: str
    cluster: int
    score: float
    flagged: bool
    context: str


class Anomalies(BaseModel):
    total: int
    flagged: int
    threshold: float | None
    items: list[Outlier]


class ProfileFeature(BaseModel):
    name: str
    value: str
    median: str
    percentile: float


class Profile(Outlier):
    flows_count: int | None
    cluster_size: int
    features: list[ProfileFeature]


class Diagnostics:
    """Один лес на индекс. Контекст показывает отличия от медианы по всей выборке."""

    def __init__(self, model):
        from sklearn.ensemble import IsolationForest

        self.model = model
        z = model.vectors
        self.delta = z - np.median(z, axis=0)
        self.percentiles = model.reference_df[model.features].rank(
            pct=True, method="max"
        )
        self.threshold = None
        self.scores = np.zeros(len(z))
        self.flags = np.zeros(len(z), dtype=bool)
        if len(z) >= 10 and np.any(np.ptp(z, axis=0)):
            forest = IsolationForest(
                n_estimators=128, random_state=42, contamination=0.01, n_jobs=1
            ).fit(z)
            self.threshold = -float(forest.offset_)
            self.scores = -forest.score_samples(z)
            self.flags = self.scores > self.threshold
        self.order = np.argsort(-self.scores, kind="stable")

    def item(self, i):
        if self.threshold is None:
            context = "Для оценки нужны минимум 10 хостов с различающимися профилями."
        else:
            features = []
            for j in np.argsort(-np.abs(self.delta[i]))[:2]:
                d = self.delta[i, j]
                if abs(d) > 0.005:
                    features.append(f"{FEATURE_NAMES[j]} {d:+.2f} σ")
            context = ", ".join(features) or "Значения близки к медианам"
        return Outlier(
            host_id=self.model.host_ids[i],
            cluster=int(self.model.reference_df.cluster.iloc[i]),
            score=float(self.scores[i]),
            flagged=bool(self.flags[i]),
            context=context,
        )

    def anomalies(self, limit, only_flagged, cluster):
        idx = self.order
        if self.threshold is None:
            idx = idx[:0]
        if cluster is not None:
            idx = idx[self.model.reference_df.cluster.to_numpy()[idx] == cluster]
        total, flagged = len(idx), int(self.flags[idx].sum())
        if only_flagged:
            idx = idx[self.flags[idx]]
        return Anomalies(
            total=total,
            flagged=flagged,
            threshold=self.threshold,
            items=[self.item(i) for i in idx[:limit]],
        )

    def profile(self, host, overview):
        table = self.model.reference_df
        i = table.index.get_loc(host)
        row = table.iloc[i]
        group = next(c for c in overview.clusters if c.cluster == row.cluster)
        features = []
        for j, key in enumerate(self.model.features):
            value = group.median[key]
            median = formatted(j, value)
            if j not in (4, 5, 8) and not value.is_integer():
                median = f"{value:,.1f}".replace(",", " ")
            features.append(
                ProfileFeature(
                    name=FEATURE_NAMES[j],
                    value=formatted(j, row[key]),
                    median=median,
                    percentile=float(self.percentiles.iloc[i, j]),
                )
            )
        return Profile(
            **self.item(i).model_dump(),
            flows_count=int(row.flows_count) if "flows_count" in row else None,
            cluster_size=group.count,
            features=features,
        )
