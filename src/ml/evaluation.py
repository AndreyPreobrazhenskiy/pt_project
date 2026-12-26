"""Внутренние метрики и независимая по времени проверка соседей."""

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.ml.model_trainer import FEATURES, rank_scores, transform


def clustering(table):
    """Одни и те же объекты в каждой оценке силуэта. DB и ARI по всем хостам."""
    table = table.sort_values("src_computer")
    z = StandardScaler().fit_transform(transform(table))
    rng = np.random.default_rng(42)
    subset = rng.choice(len(z), min(len(z), 2500), replace=False)
    scores, methods = [], []
    distinct = len(np.unique(z, axis=0))
    k_used = min(6, distinct)

    def evaluate(factory):
        labels, other = (factory(seed).fit_predict(z) for seed in (42, 8))
        if not 1 < len(np.unique(labels[subset])) < len(subset):
            return None
        return {
            "silhouette": round(float(silhouette_score(z[subset], labels[subset])), 5),
            "davies_bouldin": round(float(davies_bouldin_score(z, labels)), 5),
            "ari": round(float(adjusted_rand_score(labels, other)), 5),
            "smallest": int(np.unique(labels, return_counts=True)[1].min()),
            "groups": len(np.unique(labels)),
        }

    with threadpool_limits(limits=1):
        for k in range(2, min(10, distinct, len(z) - 1) + 1):
            result = evaluate(
                lambda seed, k=k: KMeans(n_clusters=k, n_init=10, random_state=seed)
            )
            if result:
                scores.append({"k": k, **result})
                if k == k_used:
                    methods.append({"method": "KMeans", **result})
        if methods:
            for name, factory in (
                (
                    "MiniBatchKMeans",
                    lambda seed: MiniBatchKMeans(
                        n_clusters=k_used, n_init=10, random_state=seed
                    ),
                ),
                (
                    "GaussianMixture",
                    lambda seed: GaussianMixture(
                        n_components=k_used, n_init=3, random_state=seed
                    ),
                ),
            ):
                result = evaluate(factory)
                if result:
                    methods.append({"method": name, **result})
    return {"sample": len(subset), "scores": scores, "methods": methods}


def _nearest(distances, query):
    distances[np.arange(len(query)), query] = np.inf
    return np.argsort(distances, axis=1, kind="stable")[:, :5]


def temporal_check(first, second, n_queries=1500):
    """Соседей выбираем на первой неделе, их расстояния измеряем на второй."""
    first = first.set_index("src_computer")
    second = second.set_index("src_computer")
    ids = first.index.intersection(second.index).sort_values()
    if len(ids) < 6:
        raise ValueError("Для сравнения нужно минимум шесть общих хостов.")
    scaler = StandardScaler().fit(transform(first))
    a = scaler.transform(transform(first.loc[ids]))
    b = scaler.transform(transform(second.loc[ids]))
    rng = np.random.default_rng(42)
    sample = rng.choice(len(ids), min(len(ids), n_queries), replace=False)
    # Сравниваем старый и расширенный поиск на одних и тех же парах.
    # Оба варианта оценки используют только масштаб первой недели.
    base = a[:, : len(FEATURES)]
    targets = {"base": b[:, : len(FEATURES)], "extended": b}
    methods = ("random", "cosine", "baseline", "model")
    results = {name: {m: [] for m in methods} for name in targets}
    with threadpool_limits(limits=1):
        for offset in range(0, len(sample), 50):
            q = sample[offset : offset + 50]
            distances = {
                "random": rng.random((len(q), len(ids))),
                "cosine": pairwise_distances(base[q], base, metric="cosine"),
                "baseline": -rank_scores(base[q], base),
                "model": -rank_scores(a[q], a),
            }
            selections = {m: _nearest(d, q).copy() for m, d in distances.items()}
            for name, target in targets.items():
                future = pairwise_distances(target[q], target)
                reference = _nearest(future, q)
                for key, neighbors in selections.items():
                    d = np.take_along_axis(future, neighbors, axis=1).mean(axis=1)
                    overlap = (
                        (neighbors[:, :, None] == reference[:, None, :])
                        .any(axis=2)
                        .mean(axis=1)
                    )
                    results[name][key].extend(zip(d, overlap))

    def summarize(values):
        distance, overlap = np.mean(values, axis=0)
        return {
            "distance": round(float(distance), 5),
            "overlap": round(float(overlap), 5),
        }

    report = {
        name: {method: summarize(values) for method, values in rows.items()}
        for name, rows in results.items()
    }
    return {
        "common": len(ids),
        "queries": len(sample),
        **report["base"],
        "extended": report["extended"],
    }
