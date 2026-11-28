"""Citi Bike 2025-09 tidal-flow prototype.

Run:
    streamlit run app.py

Data:
    data/processed/202509_start_station_hour.parquet
    data/processed/202509_od_flow.parquet
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
from plotly.colors import hex_to_rgb, unlabel_rgb

BASE = Path(__file__).resolve().parent
STATION_HOUR_PATH = BASE / "data" / "processed" / "202509_start_station_hour.parquet"
OD_PATH = BASE / "data" / "processed" / "202509_od_flow.parquet"

REQUIRED_SH_COLS = {
    "hour",
    "start_station_id",
    "start_station_name",
    "start_lat",
    "start_lng",
    "trip_count",
}
REQUIRED_OD_COLS = {
    "hour",
    "start_station_id",
    "start_station_name",
    "start_lat",
    "start_lng",
    "end_station_id",
    "end_station_name",
    "end_lat",
    "end_lng",
    "trip_count",
}

st.set_page_config(
    page_title="Citi Bike 潮汐流动",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ColorBrewer palettes only: Set1 for semantic red/blue, Blues for arc direction.
SET1 = px.colors.qualitative.Set1          # ColorBrewer qualitative
BLUES = px.colors.sequential.Blues         # ColorBrewer sequential


def to_rgba(color: str, alpha: int = 220) -> list[int]:
    """Convert ColorBrewer '#rrggbb' or 'rgb(...)' to pydeck RGBA."""
    if color.startswith("#"):
        r, g, b = hex_to_rgb(color)
    else:
        r, g, b = unlabel_rgb(color)
    return [int(r), int(g), int(b), int(alpha)]


COLOR_INFLOW = to_rgba(SET1[1], 225)       # blue: net inflow
COLOR_OUTFLOW = to_rgba(SET1[0], 225)      # red: net outflow
COLOR_NEUTRAL = to_rgba(SET1[8], 150)      # grey: net zero
COLOR_ARC_SOURCE = to_rgba(BLUES[-1], 210) # dark blue: origin
COLOR_ARC_TARGET = to_rgba(BLUES[4], 210)  # light blue: destination
COLOR_LINE = SET1[1]


def mock_llm_parse(text: str) -> dict[str, int] | None:
    """Rule-based stand-in for an LLM parser; no API key or network needed.

    Returns {"start_hour": int, "end_hour": int, "top_n": int}.
    The prototype slider is single-hour, so start_hour == end_hour.
    """
    text = (text or "").strip()
    if not text:
        return None

    top_n = 50
    top_match = re.search(r"(?:top|前)\s*(\d{1,3})", text, flags=re.IGNORECASE)
    if top_match:
        top_n = max(1, min(50, int(top_match.group(1))))

    # Explicit time expressions: "8点", "18时", "7:00".
    hours = [
        int(value)
        for value in re.findall(r"(\d{1,2})\s*(?:点|时|:\s*00)", text)
        if 0 <= int(value) <= 23
    ]
    if hours:
        hour = hours[0]
    elif "早高峰" in text or "早上" in text or "上午" in text:
        hour = 8
    elif "晚高峰" in text or "傍晚" in text or "晚上" in text:
        hour = 18
    elif "平峰" in text or "中午" in text or "午间" in text:
        hour = 12
    elif "凌晨" in text:
        hour = 3
    else:
        hour = 8

    return {"start_hour": hour, "end_hour": hour, "top_n": top_n}


@st.cache_data(show_spinner="正在加载并预处理 Citi Bike 数据…")
def load_data() -> dict[str, object]:
    """Load both parquet files once; derive all hour-level views once."""
    missing = [str(p) for p in (STATION_HOUR_PATH, OD_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError("缺少数据文件：" + "；".join(missing))

    sh = pd.read_parquet(STATION_HOUR_PATH)
    od = pd.read_parquet(OD_PATH)

    missing_sh = REQUIRED_SH_COLS - set(sh.columns)
    missing_od = REQUIRED_OD_COLS - set(od.columns)
    if missing_sh or missing_od:
        raise ValueError(
            "Parquet 字段不完整："
            f"站点-小时缺 {sorted(missing_sh)}；OD 缺 {sorted(missing_od)}"
        )

    sh["hour"] = sh["hour"].astype("int8")
    od["hour"] = od["hour"].astype("int8")
    sh["start_station_id"] = sh["start_station_id"].astype("string")
    od["start_station_id"] = od["start_station_id"].astype("string")
    od["end_station_id"] = od["end_station_id"].astype("string")

    # 1) 24-hour line / metric totals.
    hourly = (
        sh.groupby("hour", observed=True)["trip_count"]
        .sum()
        .reindex(range(24), fill_value=0)
        .rename("trip_count")
        .reset_index()
    )

    # 2) Top 5 departure stations for every hour.
    start_hour = (
        sh.groupby(["hour", "start_station_id"], observed=True)
        .agg(
            station_name=("start_station_name", "first"),
            trip_count=("trip_count", "sum"),
        )
        .reset_index()
    )

    # 3) Top 5 arrival stations for every hour (OD-valid records only).
    end_hour = (
        od.groupby(["hour", "end_station_id"], observed=True)
        .agg(
            station_name=("end_station_name", "first"),
            trip_count=("trip_count", "sum"),
        )
        .reset_index()
    )

    # 4) Top 50 OD arcs per hour; precomputed once to keep slider responsive.
    od_top50 = (
        od.sort_values(
            ["hour", "trip_count", "start_station_id", "end_station_id"],
            ascending=[True, False, True, True],
        )
        .groupby("hour", observed=True, sort=False)
        .head(50)
        .reset_index(drop=True)
    )

    # 5) Net flow per station-hour: departures from station-hour table,
    #    arrivals from the OD table. Outer join keeps end-only stations.
    out = (
        sh.groupby(["hour", "start_station_id"], observed=True)
        .agg(
            station_name=("start_station_name", "first"),
            lat=("start_lat", "median"),
            lng=("start_lng", "median"),
            outflow=("trip_count", "sum"),
        )
        .reset_index()
        .rename(columns={"start_station_id": "station_id"})
    )
    incoming = (
        od.groupby(["hour", "end_station_id"], observed=True)
        .agg(
            station_name=("end_station_name", "first"),
            lat=("end_lat", "median"),
            lng=("end_lng", "median"),
            inflow=("trip_count", "sum"),
        )
        .reset_index()
        .rename(columns={"end_station_id": "station_id"})
    )
    net = out.merge(
        incoming,
        on=["hour", "station_id"],
        how="outer",
        suffixes=("_out", "_in"),
    )
    net["station_name"] = net["station_name_out"].combine_first(net["station_name_in"])
    net["lat"] = net["lat_out"].combine_first(net["lat_in"])
    net["lng"] = net["lng_out"].combine_first(net["lng_in"])
    net["outflow"] = net["outflow"].fillna(0).astype("int32")
    net["inflow"] = net["inflow"].fillna(0).astype("int32")
    net["net"] = net["inflow"] - net["outflow"]
    net["abs_net"] = net["net"].abs().astype("int32")
    net = net[["hour", "station_id", "station_name", "lat", "lng",
               "outflow", "inflow", "net", "abs_net"]]
    net["position"] = net[["lng", "lat"]].to_numpy().tolist()

    # 6) Semantic colors for points (one RGBA list per row).
    net["point_color"] = [
        COLOR_INFLOW if value > 0 else (COLOR_OUTFLOW if value < 0 else COLOR_NEUTRAL)
        for value in net["net"].tolist()
    ]

    global_abs_max = max(float(net["abs_net"].max()), 1.0)
    return {
        "hourly": hourly,
        "start_hour": start_hour,
        "end_hour": end_hour,
        "od_top50": od_top50,
        "net": net,
        "global_abs_max": global_abs_max,
        "od_trip_sum": int(od["trip_count"].sum()),
        "sh_trip_sum": int(sh["trip_count"].sum()),
    }


# ---------------------------------------------------------------------------
# Load with a clear failure message.
# ---------------------------------------------------------------------------
try:
    data = load_data()
except FileNotFoundError as exc:
    st.error(f"{exc}")
    st.info("请先运行下面的命令生成两个 Parquet，再刷新页面：")
    st.code("python analyze.py\npython od_flow.py", language="bash")
    st.stop()
except Exception as exc:
    st.error(f"读取 Parquet 失败：{exc}")
    st.info("请检查文件是否损坏，并先运行 `python analyze.py` 和 `python od_flow.py`。")
    st.stop()

hourly = data["hourly"]
start_hour = data["start_hour"]
end_hour = data["end_hour"]
od_top50 = data["od_top50"]
net_all = data["net"]
global_abs_max = data["global_abs_max"]

# ---------------------------------------------------------------------------
# Header + top slider (must run before all filtering).
# ---------------------------------------------------------------------------
st.title("🚲 Citi Bike 纽约共享单车潮汐流动")
st.caption(
    f"2025 年 9 月 · {int(data['sh_trip_sum']):,} 次有效骑行 · "
    f"{int(data['od_trip_sum']):,} 条可匹配 O-D 记录"
)

# Natural-language query module (mock LLM: no API key required).
if "hour_slider" not in st.session_state:
    st.session_state["hour_slider"] = 8

with st.container(border=True):
    st.subheader("🤖 自然语言查询")
    query = st.text_input(
        "🤖 AI 智能助手：输入你想查询的条件",
        key="nl_query",
        placeholder="例如：查看早高峰 8 点，提取 Top 20 流向",
    )
    if st.button("执行查询", type="primary"):
        result = mock_llm_parse(query)
        if result is None:
            st.warning("请先输入查询条件，例如：查看晚高峰 18 点。")
        else:
            # This must happen BEFORE st.slider is instantiated.
            st.session_state["ai_result"] = result
            st.session_state["hour_slider"] = int(result["start_hour"])
    st.caption("当前为 Mock LLM 模式：规则解析，不调用真实 API，无需 API Key。")

hour = st.slider(
    "选择小时（0–23）",
    min_value=0,
    max_value=23,
    step=1,
    format="%d:00",
    key="hour_slider",
    help="拖动滑块，左侧指标、折线参考线和地图会同步刷新。",
)

# If the user manually drags away from the AI-selected hour, drop the stale
# AI message and revert to the default Top 50.
ai_result = st.session_state.get("ai_result")
if ai_result and int(ai_result["start_hour"]) != int(hour):
    st.session_state.pop("ai_result", None)
    ai_result = None
top_n = int(ai_result["top_n"]) if ai_result else 50

if ai_result:
    st.info(
        f"🤖 AI 解析结果：当前时间设定为 {int(hour)} 点，"
        f"提取 Top {top_n} 流向"
    )
    with st.expander("查看 Mock LLM 返回的 JSON"):
        st.json(ai_result)

# All filtering happens only after `hour` is known.
current_total = int(hourly.loc[hourly["hour"].eq(hour), "trip_count"].iloc[0])
start_top5 = (
    start_hour.loc[start_hour["hour"].eq(hour)]
    .nlargest(5, "trip_count")[["station_name", "trip_count"]]
    .reset_index(drop=True)
)
end_top5 = (
    end_hour.loc[end_hour["hour"].eq(hour)]
    .nlargest(5, "trip_count")[["station_name", "trip_count"]]
    .reset_index(drop=True)
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("当前小时概览")
    st.metric("总订单量", f"{current_total:,}", help="来自站点-小时表 trip_count 合计")
    st.caption(f"当前小时：{hour:02d}:00–{hour:02d}:59")

    st.subheader("Top 5 起始站点")
    st.dataframe(
        start_top5.rename(columns={"station_name": "起始站点", "trip_count": "订单量"}),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Top 5 结束站点")
    st.dataframe(
        end_top5.rename(columns={"station_name": "结束站点", "trip_count": "订单量"}),
        hide_index=True,
        width="stretch",
    )
    st.caption("结束站点仅统计终点有效的 O-D 记录。")

# ---------------------------------------------------------------------------
# Line chart
# ---------------------------------------------------------------------------
st.subheader("全天 24 小时分时订单量")
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=hourly["hour"],
        y=hourly["trip_count"],
        mode="lines+markers",
        name="订单量",
        line=dict(color=COLOR_LINE, width=2.5),
        marker=dict(size=5),
        hovertemplate="%{x}:00<br>订单量 %{y:,}<extra></extra>",
    )
)
fig.add_trace(
    go.Scatter(
        x=[hour],
        y=[current_total],
        mode="markers",
        marker=dict(size=12, color=SET1[0], line=dict(color=SET1[8], width=2)),
        name="当前小时",
        hoverinfo="skip",
        showlegend=False,
    )
)
fig.add_vline(
    x=hour,
    line_width=2,
    line_dash="dash",
    line_color=SET1[0],
    annotation_text=f"{hour:02d}:00",
    annotation_position="top",
)
fig.update_layout(
    height=330,
    margin=dict(l=10, r=10, t=35, b=10),
    xaxis=dict(title="小时", tickmode="linear", dtick=1, range=[-0.5, 23.5]),
    yaxis=dict(title="订单量", rangemode="tozero"),
    hovermode="x unified",
    showlegend=False,
)
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------------
st.subheader("OD 流向地图")
st.caption("蓝色系：起点深、终点浅；圆点：蓝色净流入、红色净流出、灰色持平。")

arcs = (
    od_top50.loc[od_top50["hour"].eq(hour)]
    .nlargest(top_n, "trip_count")
    .copy()
)
points = net_all.loc[net_all["hour"].eq(hour)].copy()

# Arc width: normalize current-hour Top 50 counts to 1–8 px.
if len(arcs):
    lo = float(arcs["trip_count"].min())
    hi = float(arcs["trip_count"].max())
    if hi > lo:
        arcs["width"] = 1.0 + 7.0 * (arcs["trip_count"] - lo) / (hi - lo)
    else:
        arcs["width"] = 4.0
    arcs["source_position"] = arcs[["start_lng", "start_lat"]].to_numpy().tolist()
    arcs["target_position"] = arcs[["end_lng", "end_lat"]].to_numpy().tolist()
    arcs["source_color"] = [COLOR_ARC_SOURCE] * len(arcs)
    arcs["target_color"] = [COLOR_ARC_TARGET] * len(arcs)

# Point radius: one global scale across all hours, so screenshots are comparable.
if len(points):
    points["radius_m"] = 30.0 + 300.0 * np.sqrt(
        points["abs_net"].astype(float) / global_abs_max
    )

layers: list[pdk.Layer] = []
arc_error: str | None = None
if len(arcs):
    try:
        layers.append(
            pdk.Layer(
                "ArcLayer",
                data=arcs,
                get_source_position="source_position",
                get_target_position="target_position",
                get_source_color="source_color",
                get_target_color="target_color",
                get_width="width",
                width_min_pixels=1,
                width_max_pixels=8,
                pickable=True,
                auto_highlight=True,
                great_circle=False,
            )
        )
    except Exception as exc:  # pragma: no cover - defensive UI path
        arc_error = str(exc)

if len(points):
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=points,
            get_position="position",
            get_radius="radius_m",
            get_fill_color="point_color",
            radius_min_pixels=2,
            radius_max_pixels=24,
            pickable=True,
            auto_highlight=True,
            stroked=False,
            opacity=0.85,
        )
    )

if not len(arcs):
    st.warning("当前小时没有可绘制的 OD 流向，已降级为仅显示站点散点。")
elif arc_error:
    st.warning(f"ArcLayer 构造失败，已降级为仅显示站点散点：{arc_error}")

if not layers:
    st.error("当前小时既无 OD 流向也无站点数据，无法绘图。")
else:
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=40.73,
            longitude=-73.99,
            zoom=10.5,
            pitch=0,
            bearing=0,
        ),
        map_style="light",
        tooltip={
            "html": (
                "<b>{start_station_name} → {end_station_name}</b><br/>"
                "流量：{trip_count}<br/><b>{station_name}</b><br/>"
                "流入：{inflow}　流出：{outflow}　净流量：{net}"
            )
        },
    )
    try:
        st.pydeck_chart(deck, width="stretch")
    except Exception as exc:
        st.error(f"PyDeck 地图渲染失败：{exc}")
        st.info("降级方案：下方显示当前小时 Top 50 流向表，地图可稍后重试。")
        st.dataframe(
            arcs[
                [
                    "start_station_name",
                    "end_station_name",
                    "trip_count",
                ]
            ].rename(
                columns={
                    "start_station_name": "起始站点",
                    "end_station_name": "结束站点",
                    "trip_count": "骑行量",
                }
            ),
            hide_index=True,
            width="stretch",
        )

st.caption(
    f"当前小时：{hour}，Top {top_n} 流向，共 {len(arcs)} 条 OD 记录"
)
st.caption(
    "口径说明：总订单量与起始站点来自站点-小时表；结束站点和 OD 弧线来自 OD 表；净流量 = OD 到达 − 站点-小时出发。"
)
