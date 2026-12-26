import logging
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from copy import deepcopy
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from scalar_fastapi import AgentScalarConfig, get_scalar_api_reference
from starlette.concurrency import run_in_threadpool

from src.api.datasets import MAX_UPLOAD, Snapshot, prepare_upload
from src.api.storage import SearchEntry, Store
from src.ml.analytics import Anomalies, Cloud, Overview, Profile, cloud
from src.ml.model_trainer import MODEL_DIR, ROOT

logger = logging.getLogger(__name__)


class HostRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
    )

    host_id: str = Field(
        min_length=1,
        max_length=128,
        description="ID исходного компьютера без учёта регистра.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        strict=True,
        description="Максимальное количество соседей в ответе.",
    )


class FeatureComparison(BaseModel):
    name: str
    query: str
    neighbor: str
    gap: float = Field(
        description="Модуль разности признаков в единицах стандартного отклонения после преобразования."
    )


class SimilarHost(BaseModel):
    host_id: str
    similarity_score: float = Field(
        description="Сходство 1 / (1 + RMS) от 0 до 1. Единица соответствует совпадающим профилям."
    )
    cluster: int
    reason: str
    comparison: list[FeatureComparison]


class PredictionResponse(BaseModel):
    query_host: str
    query_cluster: int
    most_similar_hosts: list[SimilarHost]


class ServiceInfo(BaseModel):
    message: str
    docs: str
    health: str


Source = Literal["demo", "trained", "custom"]


class Health(BaseModel):
    status: Literal["ok"]
    source: Source


class ClusterStats(BaseModel):
    total_hosts: int
    num_clusters: int
    cluster_distribution: dict[str, int]
    example_host: str = Field(description="ID из текущей выборки для проверки поиска.")
    source: Source
    dataset_id: str
    feature_count: int


class ApiError(BaseModel):
    detail: str


UNAVAILABLE = {503: {"description": "Индекс недоступен", "model": ApiError}}
MISSING = {
    404: {"description": "Хост отсутствует в выборке", "model": ApiError},
    **UNAVAILABLE,
}
PREFIX = "/api/v1"


def document(schema, snapshot):
    """Примеры принадлежат именно той версии индекса, которую видит клиент."""
    spec = deepcopy(schema)
    host = snapshot.stats["example_host"]
    query = {
        "host_id": host,
        "top_k": min(5, max(1, snapshot.stats["total_hosts"] - 1)),
    }
    paths = spec["paths"]
    spec["info"]["description"] += (
        f" Активный набор содержит {snapshot.stats['total_hosts']} хостов. Пример ID: `{host}`."
    )
    req = spec["components"]["schemas"]["HostRequest"]
    req["examples"] = [query]
    req["properties"]["host_id"]["examples"] = [host]
    paths[PREFIX + "/find_similar"]["post"]["requestBody"]["content"][
        "application/json"
    ]["example"] = query
    paths[PREFIX + "/hosts/{host_id}"]["get"]["parameters"][0]["example"] = host
    examples = {
        "/health": {"status": "ok", "source": snapshot.stats["source"]},
        PREFIX + "/stats": snapshot.stats,
        PREFIX + "/analytics": snapshot.summary.model_dump(),
        PREFIX + "/points": cloud(snapshot.model, None, 2).model_dump(),
        PREFIX + "/find_similar": snapshot.model.find_similar_and_explain(host, 1),
        PREFIX + "/hosts/{host_id}": snapshot.diagnostics.profile(
            host, snapshot.summary
        ).model_dump(),
        PREFIX + "/anomalies": snapshot.diagnostics.anomalies(
            2, True, None
        ).model_dump(),
    }
    for path, result in examples.items():
        method = "post" if path.endswith("find_similar") else "get"
        paths[path][method]["responses"]["200"]["content"]["application/json"][
            "example"
        ] = result
    return spec


def create_app(models_dir: Path = MODEL_DIR, state_dir: Path | None = None) -> FastAPI:
    directory = state_dir or (
        ROOT / "state" if models_dir == MODEL_DIR else models_dir / ".state"
    )
    changing = Lock()

    @contextmanager
    def update_dataset():
        if not changing.acquire(blocking=False):
            raise HTTPException(409, "Набор уже обновляется. Повторите позже.")
        try:
            yield
        finally:
            changing.release()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = app.state
        state.current = None
        state.default = None
        state.custom = None
        try:
            state.store = Store(directory / "nta.sqlite3")
            state.default = Snapshot.default(models_dir)
            state.current = state.default
            active, data = state.store.custom()
            if data is not None:
                state.custom = Snapshot.restore(data)
                if active:
                    state.current = state.custom
        except Exception:
            logger.exception("Ошибка чтения индекса или локального состояния")
            if state.current is not None:
                state.store.select(False)
        yield
        state.current = state.custom = state.default = None

    app = FastAPI(
        title="NTA Host Similarity Service",
        version="2.0.0",
        description="Поиск и сравнение профилей сетевой активности. После смены данных обновите страницу документации.",
        openapi_tags=[
            {"name": name} for name in ("Хосты", "История", "Данные", "Сервис")
        ],
        docs_url=None,
        lifespan=lifespan,
    )
    original_schema = app.openapi

    def current_schema():
        current = getattr(app.state, "current", None)
        if current is None:
            return original_schema()
        if not hasattr(current, "schema"):
            current.schema = document(original_schema(), current)
        return current.schema

    app.openapi = current_schema

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        start = perf_counter()
        response = await call_next(request)
        if request.url.path == app.openapi_url:
            response.headers["Cache-Control"] = "no-store"
        route = getattr(
            request.scope.get("route"),
            "path",
            app.openapi_url if request.url.path == app.openapi_url else "unknown",
        )
        logging.getLogger("uvicorn.error").log(
            logging.WARNING if response.status_code >= 400 else logging.INFO,
            "%s %s %d %.1f ms",
            request.method,
            route,
            response.status_code,
            (perf_counter() - start) * 1000,
        )
        return response

    @app.exception_handler(sqlite3.Error)
    async def storage_error(request, error):
        logger.exception("Ошибка SQLite")
        return JSONResponse(
            status_code=503,
            content={
                "detail": "Хранилище недоступно. Проверьте права на каталог state и место на диске."
            },
        )

    @app.exception_handler(Exception)
    async def unexpected(request, error):
        logger.exception("Не удалось выполнить запрос")
        return JSONResponse(
            status_code=500,
            content={"detail": "Ошибка обработки запроса. Подробности в журнале API."},
        )

    def ready() -> Snapshot:
        current = app.state.current
        if current is None:
            raise HTTPException(
                503, "Не удалось открыть индекс или базу данных. Проверьте журнал API."
            )
        return current

    def lookup(host):
        snapshot = ready()
        host = host.strip().upper()
        if host not in snapshot.model.reference_df.index:
            raise HTTPException(404, "Хост не найден в выбранном наборе.")
        return snapshot, host

    @app.get("/docs", include_in_schema=False)
    def scalar_docs(request: Request):
        base_url = str(request.base_url).rstrip("/")
        return get_scalar_api_reference(
            openapi_url=request.url_for("openapi").path,
            title=f"{app.title} | Scalar",
            servers=[{"url": base_url}],
            scalar_js_url="https://cdn.jsdelivr.net/npm/@scalar/api-reference@1.89.0/dist/browser/standalone.js",
            default_open_all_tags=True,
            show_developer_tools="never",
            agent=AgentScalarConfig(disabled=True),
            hide_open_in_ai_links=True,
            telemetry=False,
            overrides={"localization": {"locale": "ru"}},
        )

    @app.get("/", tags=["Сервис"], summary="Ссылки сервиса", response_model=ServiceInfo)
    def root():
        return {
            "message": "NTA Host Similarity Service",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get(
        "/health",
        tags=["Сервис"],
        summary="Проверить готовность API",
        responses=UNAVAILABLE,
    )
    def health() -> Health:
        """Источники данных: demo (пример), trained (индекс на диске), custom (загруженные потоки)."""
        return Health(status="ok", source=ready().stats["source"])

    @app.get(
        PREFIX + "/stats",
        tags=["Хосты"],
        summary="Статистика по кластерам",
        response_model=ClusterStats,
        responses=UNAVAILABLE,
    )
    def get_stats():
        return ready().stats

    @app.get(
        PREFIX + "/analytics",
        tags=["Хосты"],
        summary="Сводка и оценка модели",
        responses=UNAVAILABLE,
    )
    def analytics() -> Overview:
        return ready().summary

    @app.get(
        PREFIX + "/points",
        tags=["Хосты"],
        summary="Хосты для диаграммы",
        responses=UNAVAILABLE,
    )
    def points(
        cluster: int | None = Query(None, ge=0), limit: int = Query(1500, ge=1, le=5000)
    ) -> Cloud:
        """Пример ответа сокращён до двух точек."""
        return cloud(ready().model, cluster, limit)

    @app.get(
        PREFIX + "/hosts/{host_id}",
        tags=["Хосты"],
        summary="Карточка хоста",
        responses=MISSING,
    )
    def profile(host_id: str) -> Profile:
        current, host = lookup(host_id)
        return current.diagnostics.profile(host, current.summary)

    @app.get(
        PREFIX + "/anomalies",
        tags=["Хосты"],
        summary="Нетипичные профили",
        responses=UNAVAILABLE,
    )
    def anomalies(
        limit: int = Query(100, ge=1, le=500),
        only_flagged: bool = True,
        cluster: int | None = Query(None, ge=0),
    ) -> Anomalies:
        """Isolation Forest. Чем выше оценка, тем необычнее активность. Пример сокращён до двух хостов."""
        return ready().diagnostics.anomalies(limit, only_flagged, cluster)

    @app.post(
        PREFIX + "/find_similar",
        tags=["Хосты"],
        summary="Найти похожие хосты",
        response_model=PredictionResponse,
        responses=MISSING,
    )
    def find_similar(payload: HostRequest, record: bool = True):
        """Поиск по всем кластерам без исходного хоста. Пример сокращён до одного соседа.
        Параметр record=false отключает запись в историю."""
        current, host = lookup(payload.host_id)
        result = current.model.find_similar_and_explain(host, payload.top_k)
        if record:
            app.state.store.record(current.key, result, payload.top_k)
        return result

    @app.get(
        PREFIX + "/history",
        tags=["История"],
        summary="Последние поиски",
        responses=UNAVAILABLE,
    )
    def history(limit: int = Query(100, ge=1, le=500)) -> list[SearchEntry]:
        return app.state.store.history(ready().key, limit)

    @app.delete(
        PREFIX + "/history",
        tags=["История"],
        summary="Очистить историю активного набора",
        responses=UNAVAILABLE,
    )
    def clear_history() -> dict[str, int]:
        current = ready()
        return {"deleted": app.state.store.clear(current.key)}

    @app.get(
        PREFIX + "/datasets",
        tags=["Данные"],
        summary="Доступные наборы",
        responses=UNAVAILABLE,
    )
    def datasets() -> dict[str, ClusterStats]:
        ready()
        return {
            key: snapshot.stats
            for key in ("default", "custom")
            if (snapshot := getattr(app.state, key))
        }

    @app.post(
        PREFIX + "/datasets/activate",
        tags=["Данные"],
        summary="Переключить набор",
        response_model=ClusterStats,
        responses={**UNAVAILABLE, 404: {"model": ApiError}, 409: {"model": ApiError}},
    )
    def activate(source: Literal["default", "custom"]):
        ready()
        with update_dataset():
            target = getattr(app.state, source)
            if target is None:
                raise HTTPException(404, "Сначала загрузите свои данные.")
            app.state.store.select(source == "custom")
            app.state.current = target
            return target.stats

    @app.post(
        PREFIX + "/datasets/upload",
        tags=["Данные"],
        summary="Загрузить потоки LANL",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/octet-stream": {
                        "schema": {"type": "string", "format": "binary"}
                    }
                },
            }
        },
        response_model=ClusterStats,
        responses={
            **UNAVAILABLE,
            413: {"model": ApiError},
            415: {"model": ApiError},
            422: {"model": ApiError},
            409: {"model": ApiError},
        },
    )
    async def upload(request: Request):
        """Содержимое CSV/TXT или GZIP в теле запроса. Формат LANL из 9 полей, UTF-8.
        До 32 МиБ, 96 МиБ после распаковки, 500 000 записей и 20 000 источников.
        Успешная загрузка заменяет предыдущую пользовательскую выборку для всей установки."""
        ready()
        if request.headers.get("content-type", "").split(";")[
            0
        ].strip().lower() not in (
            "application/octet-stream",
            "text/csv",
            "application/gzip",
        ):
            raise HTTPException(
                415, "Передайте содержимое файла с типом application/octet-stream."
            )
        with update_dataset():
            payload = bytearray()
            async for chunk in request.stream():
                if len(payload) + len(chunk) > MAX_UPLOAD:
                    raise HTTPException(413, "Допустим файл размером до 32 МиБ.")
                payload.extend(chunk)
            candidate, data = await run_in_threadpool(prepare_upload, payload)
            await run_in_threadpool(app.state.store.select, True, data)
            app.state.current = app.state.custom = candidate
            return candidate.stats

    return app


app = create_app()
