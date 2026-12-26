"""Панель NTA. Все данные, включая графики, приходят из FastAPI."""

import os
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.parse import quote

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
COLORS = ["#087F78", "#5477CA", "#D48433", "#865BBC", "#C85D70", "#439CC0"]
LABELS = {
    "unique_dst_hosts": "Адресаты",
    "unique_dst_ports": "Порты",
    "total_bytes": "Байты",
    "total_packets": "Пакеты",
    "avg_duration": "Длительность, с",
    "tcp_ratio": "Доля TCP",
    "active_hours": "Активные часы",
    "active_days": "Активные дни",
    "peak_share": "Доля в пиковый час",
}


def number(n):
    return f"{n:,}".replace(",", " ")


def volume(value):
    for unit in ["Б", "КБ", "МБ", "ГБ", "ТБ", "ПБ"]:
        if value < 1000:
            break
        value /= 1000
    return f"{value:.2f} {unit}".replace(".", ",")


def call_api(method, path, **kwargs):
    try:
        response = requests.request(
            method,
            f"{API_URL}/api/v1/{path}",
            timeout=(3, 180 if path == "datasets/upload" else 15),
            **kwargs,
        )
        response.raise_for_status()
        return response.json()
    except requests.Timeout:
        st.error("API не ответил вовремя. Повторите запрос.")
    except requests.ConnectionError:
        st.error("Нет связи с API. Проверьте запуск сервера и адрес API_URL.")
    except requests.HTTPError as error:
        status = error.response.status_code
        try:
            detail = error.response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        if status == 404 and not path.startswith("datasets"):
            st.error(
                "Такого хоста нет в выборке. Проверьте ID или выберите хост на вкладке «Кластеры»."
            )
            st.stop()
        st.error(
            detail
            if isinstance(detail, str)
            else f"Проверьте параметры запроса (HTTP {status})."
        )
    except requests.RequestException:
        st.error("Не удалось прочитать ответ API.")
    st.button("Повторить подключение")
    st.stop()


def header(stats, analytics):
    meta = analytics["dataset"]
    source = (
        "Демонстрационные данные"
        if stats["source"] == "demo"
        else meta.get("name", "Локальный индекс")
    )
    title, switch = st.columns([8, 1], vertical_alignment="center")
    dark = switch.toggle("Тёмная тема", key="dark")
    base = Path(__file__).parent
    st.html(base / "web.css")
    if dark:
        st.html(base / "dark.css")
    title.html(f"""
    <div class="nta-bar">
      <div class="nta-brand">
       <div class="nta-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
       <div><div class="nta-caption">NTA &nbsp; / &nbsp; NETWORK TRAFFIC ANALYSIS</div>
       <div class="nta-name">Анализ сетевой активности</div></div>
      </div>
      <div class="nta-status"><b></b>{escape(source)}</div>
    </div>""")
    items = [
        ("Хосты", number(stats["total_hosts"])),
        ("Кластеры", number(stats["num_clusters"])),
        ("Потоки", number(meta["rows"]))
        if meta.get("rows")
        else ("Пакеты", number(analytics["total_packets"])),
        ("Объём трафика", volume(analytics["total_bytes"])),
    ]
    cards = "".join(
        f'<div class="nta-card"><small>{title}</small><strong>{value}</strong></div>'
        for title, value in items
    )
    st.html(f'<div class="nta-metrics">{cards}</div>')


def heading(title):
    st.html(f'<div class="nta-heading">{escape(title)}</div>')


def note(text):
    st.html(f'<div class="nta-note">{escape(text)}</div>')


def open_profile(host):
    st.session_state.profile_host = host
    st.session_state.pop("profile_input", None)
    st.session_state.nav = "Карточка хоста"


def repeat_search(host, k):
    st.session_state.query = (host, k)
    st.session_state.repeat = True
    for key in ("host_input", "k_input", "result"):
        st.session_state.pop(key, None)
    st.session_state.nav = "Поиск хостов"


def search_panel(stats):
    previous_host, previous_k = st.session_state.get(
        "query", (stats["example_host"], 5)
    )
    with st.form("search"):
        field, amount, action = st.columns([3, 1.3, 1.1], vertical_alignment="bottom")
        host = field.text_input(
            "ID компьютера", value=previous_host, max_chars=128, key="host_input"
        )
        k = amount.number_input("Количество соседей", 1, 50, previous_k, key="k_input")
        with action:
            submitted = st.form_submit_button(
                "Найти хосты", icon=":material/search:", type="primary", width="stretch"
            )
    repeat = st.session_state.pop("repeat", False)
    if submitted or "query" not in st.session_state:
        st.session_state.pop("result", None)
        st.session_state.query = host.strip().upper(), k
    host, k = st.session_state.query
    if not host:
        st.warning("Введите ID компьютера.")
        return
    if "result" not in st.session_state:
        st.session_state.result = call_api(
            "POST",
            "find_similar" if submitted or repeat else "find_similar?record=false",
            json={"host_id": host, "top_k": k},
        )
    result = st.session_state.result
    matches = result["most_similar_hosts"]
    if not matches:
        st.info("В выборке всего один хост. Для сравнения добавьте другие хосты.")
        return
    ids = [row["host_id"] for row in matches]
    left, right = st.columns([1, 1.22], gap="medium")
    with left, st.container(border=True):
        heading(f"{host} · кластер {result['query_cluster']}")
        st.caption("Соседи по убыванию сходства")
        st.table(
            [
                {
                    "Хост": m["host_id"],
                    "Сходство": f"{m['similarity_score']:.6f}",
                    "Кластер": m["cluster"],
                }
                for m in matches
            ],
            hide_index=True,
            height=440 if len(ids) > 12 else "content",
        )
        with st.container(horizontal=True):
            st.button(
                "Карточка хоста",
                icon=":material/badge:",
                on_click=open_profile,
                args=(host,),
            )
            st.download_button(
                "Скачать результаты CSV",
                data=export_csv(matches),
                file_name="neighbors.csv",
                mime="text/csv",
                icon=":material/download:",
                on_click="ignore",
            )
    with right, st.container(border=True):
        label, select = st.columns([1, 1], vertical_alignment="center")
        with label:
            heading("Сравнение")
        choice = select.selectbox(
            "Сосед", ids, label_visibility="collapsed", key=f"pair_{host}_{k}"
        )
        m = matches[ids.index(choice)]
        note(m["reason"])
        st.table(
            [
                {
                    "Признак": r["name"][0].upper() + r["name"][1:],
                    host: r["query"],
                    choice: r["neighbor"],
                    "Разрыв, σ": f"{r['gap']:.3f}",
                }
                for r in m["comparison"]
            ],
            hide_index=True,
        )
        st.caption(
            "Разрыв измеряется после масштабирования. Чем он меньше, тем ближе значения."
        )
        st.button(
            "Открыть профиль соседа",
            on_click=open_profile,
            args=(choice,),
            icon=":material/arrow_forward:",
        )
    with st.expander("Как рассчитывается сходство"):
        st.write(
            f"Количество признаков в сравнении — {stats['feature_count']}. "
            "Сходство равно 1 / (1 + RMS), где RMS означает среднеквадратичную разность "
            "масштабированных признаков. Значение 1 соответствует одинаковым профилям. Это не вероятность."
        )


def export_csv(matches):
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";")
    writer.writerow(["Хост", "Сходство", "Кластер", "Объяснение"])
    for m in matches:
        name = m["host_id"]
        if name.startswith(("=", "+", "-", "@")):
            name = "'" + name
        writer.writerow([name, m["similarity_score"], m["cluster"], m["reason"]])
    return buf.getvalue().encode("utf-8-sig")


def bars(items):
    html = ""
    for label, frac, text, color in items:
        html += f'<div class="nta-row"><b>{label}</b><div class="nta-track"><div style="width:{frac * 100:.3f}%;background:{color};height:100%;border-radius:5px"></div></div><div class="nta-value">{text}</div></div>'
    st.html(html)


def chart_config():
    ink, grid = (
        ("#CDDAE7", "#304354") if st.session_state.dark else ("#25405A", "#DBE5EB")
    )
    return {
        "view": {"stroke": None},
        "axis": {"labelColor": ink, "titleColor": ink, "gridColor": grid},
    }


def clusters_panel(stats, overview):
    keys = list(LABELS)[: stats["feature_count"]]
    clusters = overview["clusters"]
    left, right = st.columns([1, 1.5], gap="medium")
    with left, st.container(border=True):
        heading("Хосты по кластерам")
        n = stats["total_hosts"]
        bars(
            [
                (
                    str(c["cluster"]),
                    c["count"] / n,
                    f"{number(c['count'])} · {c['count'] / n:.1%}",
                    COLORS[c["cluster"]],
                )
                for c in clusters
            ]
        )
        st.caption(
            "Каждый хост входит в одну группу. Цвета совпадают с обозначениями на диаграмме."
        )
    with right, st.container(border=True):
        heading("Профили хостов")
        a, b, c = st.columns([1.2, 1.2, 1])
        x = a.selectbox("Ось X", keys, format_func=LABELS.get)
        y = b.selectbox("Ось Y", keys, index=2, format_func=LABELS.get)
        cluster = c.selectbox(
            "Кластер", ["Все", *[str(row["cluster"]) for row in clusters]]
        )
        points = call_api(
            "GET",
            "points",
            params={} if cluster == "Все" else {"cluster": int(cluster)},
        )

        def axis(key):
            return {
                "field": key,
                "type": "quantitative",
                "title": LABELS[key],
                "scale": {
                    "type": "linear" if key in ("tcp_ratio", "peak_share") else "symlog"
                },
                "axis": {
                    "labelOverlap": "greedy",
                    **(
                        {"format": ".0%", "tickCount": 5}
                        if key in ("tcp_ratio", "peak_share")
                        else {
                            "values": [
                                0,
                                1,
                                10,
                                100,
                                1000,
                                1e4,
                                1e5,
                                1e6,
                                1e7,
                                1e8,
                                1e9,
                                1e10,
                                1e11,
                                1e12,
                                1e13,
                            ],
                            "labelExpr": "datum.value == 0 ? '0' : format(datum.value, '~s')",
                        }
                    ),
                },
            }

        spec = {
            "mark": {"type": "circle", "size": 43, "opacity": 0.63, "clip": True},
            "encoding": {
                "x": axis(x),
                "y": axis(y),
                "color": {
                    "field": "cluster",
                    "type": "nominal",
                    "scale": {
                        "domain": [v["cluster"] for v in clusters],
                        "range": COLORS,
                    },
                    "legend": None,
                },
                "tooltip": [
                    {"field": "host_id", "type": "nominal", "title": "Хост"},
                    {"field": "cluster", "type": "nominal", "title": "Кластер"},
                    *[
                        {
                            "field": key,
                            "type": "quantitative",
                            "title": LABELS[key],
                            "format": ".1%"
                            if key in ("tcp_ratio", "peak_share")
                            else ",.2f"
                            if key == "avg_duration"
                            else ",.0f",
                        }
                        for key in keys
                    ],
                ],
            },
            "params": [{"name": "zoom", "select": "interval", "bind": "scales"}],
            "config": chart_config(),
        }
        st.vega_lite_chart(
            points["points"], spec, theme=None, height=295, width="stretch"
        )
        st.caption(
            f"Показано {number(len(points['points']))} из {number(points['total'])}. Наведи курсор на точку, чтобы увидеть ID. Для долей шкала линейная, для остальных признаков используется symlog."
        )
    heading("Медианы признаков")
    st.table(
        [
            {
                "Кластер": c["cluster"],
                "Хосты": number(c["count"]),
                "Адресаты": f"{c['median']['unique_dst_hosts']:g}",
                "Порты": f"{c['median']['unique_dst_ports']:g}",
                "Объём": volume(c["median"]["total_bytes"]),
                "Пакеты": number(c["median"]["total_packets"]).removesuffix(".0"),
                "Длительность": f"{c['median']['avg_duration']:.2f} с",
                "TCP": f"{c['median']['tcp_ratio']:.1%}",
                **(
                    {
                        "Часы": f"{c['median']['active_hours']:g}",
                        "Дни": f"{c['median']['active_days']:g}",
                        "Пиковый час": f"{c['median']['peak_share']:.1%}",
                    }
                    if "active_hours" in c["median"]
                    else {}
                ),
            }
            for c in clusters
        ],
        hide_index=True,
    )


def quality_panel(meta, stats):
    temporal = meta.get("temporal")
    if temporal:
        heading("Сохраняется ли сходство через неделю?")
        st.caption(
            f"Для {number(temporal['queries'])} из {number(temporal['common'])} общих хостов выбраны пять соседей по первой неделе. На второй неделе измерено расстояние до этих же соседей."
        )
        future = temporal
        if "extended" in temporal:
            mode = st.radio(
                "Какие признаки сравнивать на второй неделе",
                ["Исходные шесть", "Все девять"],
                horizontal=True,
            )
            if mode == "Все девять":
                future = temporal["extended"]
        st.table(
            [
                {
                    "Метод на первой неделе": label,
                    "Среднее расстояние ↓": f"{future[key]['distance']:.4f}",
                    "Повторное попадание в топ-5 ↑": f"{future[key]['overlap']:.2%}",
                }
                for key, label in [
                    ("model", f"Текущий поиск ({stats['feature_count']})"),
                    ("baseline", "Прежний поиск (6)"),
                    ("cosine", "Косинусное сходство (6)"),
                    ("random", "Случайный выбор"),
                ]
                if key in future
            ],
            hide_index=True,
        )
        st.caption(
            "Чем меньше расстояние, тем ближе поведение. Последний столбец показывает долю соседей, оставшихся в пятёрке ближайших. Сравнивайте строки при одной и той же шкале."
        )
    else:
        st.info(
            "У этого набора нет раздельной проверки по двум неделям. Такая проверка доступна в полной версии LANL."
        )
    check = meta.get("clustering", {})
    if check.get("methods"):
        heading("Сравнение алгоритмов кластеризации")
        st.table(
            [
                {
                    "Алгоритм": r["method"],
                    "Группы": r["groups"],
                    "Силуэт ↑": f"{r['silhouette']:.4f}",
                    "Дэвис и Болдин ↓": f"{r['davies_bouldin']:.4f}",
                    "Стабильность ARI ↑": f"{r['ari']:.4f}",
                    "Минимальная группа": number(r["smallest"]),
                }
                for r in check["methods"]
            ],
            hide_index=True,
        )
        st.caption(
            f"Силуэт рассчитан на одной выборке из {number(check['sample'])} хостов. ARI показывает согласованность двух запусков. В приложении используется KMeans."
        )
    if not check.get("scores"):
        st.caption(
            "Нет доступных метрик кластеризации. Для оценки нужны как минимум три хоста и две разные группы."
        )
        return
    with st.container(border=True):
        heading("Выбор числа кластеров")
        metric = st.radio(
            "Метрика",
            ["Силуэт", "Дэвис и Болдин", "Стабильность ARI"],
            horizontal=True,
            label_visibility="collapsed",
        )
        key, info = {
            "Силуэт": ("silhouette", "Чем выше силуэт, тем лучше разделены группы."),
            "Дэвис и Болдин": (
                "davies_bouldin",
                "Меньшие значения соответствуют более компактным и разделённым группам.",
            ),
            "Стабильность ARI": (
                "ari",
                "Чем ближе к 1, тем лучше согласуются разбиения при двух разных инициализациях.",
            ),
        }[metric]
        scores = meta["clustering"]["scores"]
        st.vega_lite_chart(
            scores,
            {
                "config": chart_config(),
                "mark": {
                    "type": "bar",
                    "cornerRadiusTopLeft": 5,
                    "cornerRadiusTopRight": 5,
                },
                "encoding": {
                    "x": {
                        "field": "k",
                        "type": "ordinal",
                        "title": "Количество кластеров",
                        "axis": {"labelAngle": 0},
                    },
                    "y": {"field": key, "type": "quantitative", "title": metric},
                    "color": {
                        "condition": {
                            "test": f"datum.k == {stats['num_clusters']}",
                            "value": "#00796C",
                        },
                        "value": "#B4CCD7",
                    },
                    "tooltip": [
                        {"field": "k", "title": "Кластеры", "type": "ordinal"},
                        {"field": key, "title": metric, "type": "quantitative"},
                        {
                            "field": "smallest",
                            "title": "Минимальная группа",
                            "type": "quantitative",
                        },
                    ],
                },
            },
            height=248,
            width="stretch",
            theme=None,
        )
        st.caption(f"{info} В активном индексе групп — {stats['num_clusters']}.")
    note(
        "Метрики описывают сходство трафика и устойчивость групп. Для вывода о роли компьютера или наличии инцидента нужны дополнительные данные."
    )


def profile_panel(stats):
    current = st.session_state.get(
        "profile_host", st.session_state.get("query", (stats["example_host"], 5))[0]
    )
    with st.form("profile"):
        field, action = st.columns([4, 1], vertical_alignment="bottom")
        host = field.text_input("ID хоста", current, key="profile_input", max_chars=128)
        with action:
            if st.form_submit_button(
                "Открыть", icon=":material/badge:", type="primary", width="stretch"
            ):
                current = host.strip().upper()
    st.session_state.profile_host = current
    if not current:
        st.warning("Введите ID хоста.")
        return
    row = call_api("GET", "hosts/" + quote(current, safe=""))
    left, right = st.columns([1, 2], gap="medium")
    with left, st.container(border=True):
        heading(row["host_id"])
        st.write(f"Кластер {row['cluster']} · {number(row['cluster_size'])} хостов")
        if row["flows_count"] is not None:
            st.metric("Потоки", number(row["flows_count"]))
        if row["score"]:
            st.metric("Оценка Isolation Forest", f"{row['score']:.4f}")
            if row["flagged"]:
                st.warning("Профиль попал в список аномалий.")
            else:
                st.caption("Профиль ниже порога аномальности или на его границе.")
            st.caption("Наибольшие отклонения от медиан всего набора")
        note(row["context"])
        st.button(
            "Найти соседей",
            on_click=repeat_search,
            args=(row["host_id"], 5),
            icon=":material/search:",
            type="primary",
        )
    with right, st.container(border=True):
        heading("Профиль сетевой активности")
        st.table(
            [
                {
                    "Признак": f["name"][0].upper() + f["name"][1:],
                    "Значение": f["value"],
                    "Медиана кластера": f["median"],
                    "Доля хостов ≤ значения": f"{f['percentile']:.1%}",
                }
                for f in row["features"]
            ],
            hide_index=True,
        )
        st.caption(
            "Последний столбец показывает долю хостов, у которых значение признака меньше или равно значению выбранного хоста. Пиковый час — часовой интервал с наибольшим числом потоков этого источника."
        )


def anomaly_panel(stats):
    heading("Нетипичные профили")
    controls, results = st.columns([1, 2.4], gap="medium")
    with controls, st.container(border=True):
        cluster = st.selectbox(
            "Кластер", ["Все", *stats["cluster_distribution"]], key="anomaly_cluster"
        )
        flagged = st.toggle("Только выше порога", value=True)
        limit = st.selectbox("Показать до", [25, 50, 100, 200, 500], index=3)
        params = {"limit": limit, "only_flagged": flagged}
        if cluster != "Все":
            params["cluster"] = cluster
        data = call_api("GET", "anomalies", params=params)
        if data["threshold"] is None:
            st.info("Для оценки нужны минимум 10 хостов с различающимися профилями.")
            return
        st.metric(
            "Выше порога", f"{number(data['flagged'])} из {number(data['total'])}"
        )
        st.caption(
            f"Порог для всего набора — {data['threshold']:.5f}. Чем выше оценка Isolation Forest, тем необычнее профиль."
        )
        st.caption(
            "Порог настроен на 1% наиболее необычных профилей. Для вывода об инциденте нужна отдельная проверка."
        )
    with results, st.container(border=True):
        items = data["items"]
        if not items:
            st.info(
                "В этой группе нет хостов выше порога. Снимите фильтр, чтобы увидеть все оценки."
            )
            return
        pick, action = st.columns([2, 1.3], vertical_alignment="bottom")
        host = pick.selectbox("Хост для проверки", [r["host_id"] for r in items])
        action.button(
            "Открыть карточку",
            on_click=open_profile,
            args=(host,),
            icon=":material/badge:",
            width="stretch",
        )
        st.table(
            [
                {
                    "Хост": row["host_id"],
                    "Кластер": row["cluster"],
                    "Оценка": f"{row['score']:.5f}",
                    "Выше порога": "Да" if row["flagged"] else "Нет",
                    "Отклонения от медианы": row["context"],
                }
                for row in items
            ],
            hide_index=True,
            height=400 if len(items) > 10 else "content",
        )
        st.caption(
            "Отклонения измерены после масштабирования и помогают сравнить хост с выборкой. Они не показывают вклад признаков в решение леса."
        )


def history_panel():
    heading("История поиска")
    data = call_api("GET", "history", params={"limit": 500})
    if not data:
        st.info(
            "Пока нет запросов. История пополняется при нажатии «Найти хосты» и при повторном поиске."
        )
        return
    st.caption(
        "Последние 500 успешных поисков на этой установке. Показаны записи текущего набора. Время указано в UTC."
    )

    def date(row):
        return datetime.fromisoformat(row["created_at"]).strftime("%d.%m.%Y %H:%M:%S")

    with st.container(border=True):
        select, action = st.columns([4, 1], vertical_alignment="bottom")
        i = select.selectbox(
            "Запрос",
            list(range(len(data))),
            format_func=lambda i: (
                f"{date(data[i])} · {data[i]['host_id']} · до {data[i]['top_k']} соседей"
            ),
        )
        action.button(
            "Повторить поиск",
            on_click=repeat_search,
            args=(data[i]["host_id"], data[i]["top_k"]),
            icon=":material/replay:",
            width="stretch",
        )
        st.table(
            [
                {
                    "Дата и время": date(row),
                    "Хост": row["host_id"],
                    "Запрошено": row["top_k"],
                    "Ближайший хост": row["nearest"] or "—",
                    "Сходство": f"{row['score']:.6f}"
                    if row["score"] is not None
                    else "—",
                }
                for row in data
            ],
            hide_index=True,
            height=420 if len(data) > 10 else "content",
        )
    with st.expander("Очистить историю"):
        if st.button("Удалить все записи текущего набора", icon=":material/delete:"):
            call_api("DELETE", "history")
            st.rerun()


def data_panel(stats, meta):
    sets = call_api("GET", "datasets")
    left, right = st.columns([1, 1.35], gap="medium")
    with left, st.container(border=True):
        heading("Доступные наборы")
        for key, row in sets.items():
            active = row["dataset_id"] == stats["dataset_id"]
            label = {
                "demo": "Демо",
                "custom": "Свои данные",
                "trained": "Основной индекс",
            }[row["source"]]
            st.write(
                f"**{label}** · {number(row['total_hosts'])} хостов · {row['feature_count']} признаков"
            )
            if st.button(
                "Используется" if active else "Переключиться",
                key="use_" + key,
                disabled=active,
            ):
                call_api("POST", "datasets/activate", params={"source": key})
                st.rerun()
        if "skipped" in meta:
            st.caption(
                f"В активном наборе принято строк — {number(meta['rows'])}, пропущено — {number(meta['skipped'])}."
            )
        st.caption(
            "Выбор общий для всех вкладок браузера и сохраняется после перезапуска API."
        )
    with right, st.container(border=True):
        heading("Загрузка своих потоков")
        st.write(
            "CSV или TXT в UTF-8, можно сжать в GZIP. Одна строка соответствует одному потоку. Разделитель — запятая."
        )
        st.code(
            "1,3,PC01,5000,PC02,443,6,9,1800\n3601,1,PC02,5001,PC01,80,6,4,650",
            language="text",
        )
        st.caption(
            "Время в секундах, длительность, источник, порт источника, адресат, порт назначения, номер протокола, пакеты, байты."
        )
        file = st.file_uploader(
            "До 32 МиБ, после распаковки до 96 МиБ",
            type=["txt", "csv", "gz"],
            max_upload_size=32,
        )
        st.caption(
            "От 2 до 20 000 источников, максимум 500 000 записей. Сохраняются агрегаты. Новая загрузка заменит предыдущую пользовательскую выборку. Основной индекс останется доступен."
        )
        if st.button(
            "Обработать и открыть",
            disabled=file is None,
            type="primary",
            icon=":material/upload:",
        ):
            with st.spinner("Считаем признаки и сравниваем алгоритмы…"):
                call_api(
                    "POST",
                    "datasets/upload",
                    data=file.getvalue(),
                    headers={"Content-Type": "application/octet-stream"},
                )
            st.session_state.uploaded = True
            st.rerun()


def main():
    st.set_page_config(
        page_title="NTA · Анализ трафика", page_icon=":material/hub:", layout="wide"
    )
    stats = call_api("GET", "stats")
    analytics = call_api("GET", "analytics")
    if st.session_state.get("dataset_id") != stats["dataset_id"]:
        for key in list(st.session_state):
            if key not in ("nav", "dark", "uploaded"):
                del st.session_state[key]
        st.session_state.dataset_id = stats["dataset_id"]
    header(stats, analytics)
    if st.session_state.pop("uploaded", False):
        st.success(
            f"Обработано потоков — {number(analytics['dataset']['rows'])}. Для поиска попробуйте {stats['example_host']}."
        )
    sections = {
        "Поиск хостов": lambda: search_panel(stats),
        "Карточка хоста": lambda: profile_panel(stats),
        "Кластеры": lambda: clusters_panel(stats, analytics),
        "Аномалии": lambda: anomaly_panel(stats),
        "Качество модели": lambda: quality_panel(analytics["dataset"], stats),
        "История": history_panel,
        "Данные": lambda: data_panel(stats, analytics["dataset"]),
    }
    tabs = st.tabs(list(sections), on_change="rerun", key="nav")
    for tab, render in zip(tabs, sections.values()):
        if tab.open:
            with tab:
                render()


main()
