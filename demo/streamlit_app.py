from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = ROOT / "data" / "processed" / "top5_15min_panel.parquet"
ITR_PRED_PATH = ROOT / "reports" / "04_itransformer_predictions.csv"
H1_LEADERBOARD_PATH = ROOT / "reports" / "03b_leaderboard.csv"
H8_LEADERBOARD_PATH = ROOT / "reports" / "05_ablation_h8_leaderboard.csv"
H8_DETAIL_PATH = ROOT / "reports" / "05_ablation_h8_detail.csv"
PATCHTST_LEADERBOARD_PATH = ROOT / "reports" / "06_patchtst_leaderboard.csv"
PATCHTST_DETAIL_PATH = ROOT / "reports" / "06_patchtst_detail.csv"

TARGETS = ["total_requests", "total_bytes_mb", "error_rate"]
ENDPOINTS = ["image", "settings", "m", "site", "rapidgrails"]


@dataclass(frozen=True)
class DataBundle:
    panel: pd.DataFrame
    leaderboard: pd.DataFrame
    detail: pd.DataFrame
    source_label: str
    uses_demo_data: bool


st.set_page_config(
    page_title="Server Load Forecasting Demo",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


def normalize_panel(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "timestamp_utc" not in df.columns and "ds" in df.columns:
        df = df.rename(columns={"ds": "timestamp_utc"})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"])
    if "series_id" not in df.columns:
        for candidate in ["endpoint_group", "endpoint", "group"]:
            if candidate in df.columns:
                df = df.rename(columns={candidate: "series_id"})
                break
    if "series_id" not in df.columns:
        df["series_id"] = "server"
    return df.sort_values(["series_id", "timestamp_utc"]).reset_index(drop=True)


def synthetic_panel() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2026-04-01", periods=14 * 96, freq="15min")
    rows: list[dict[str, float | str | pd.Timestamp]] = []
    endpoint_scale = {
        "image": 1.6,
        "settings": 0.9,
        "m": 1.15,
        "site": 0.75,
        "rapidgrails": 0.35,
    }

    for endpoint, scale in endpoint_scale.items():
        sparsity_mask = rng.random(len(timestamps)) < (0.42 if endpoint == "rapidgrails" else 0.04)
        for i, ts in enumerate(timestamps):
            day_phase = 2 * np.pi * (ts.hour * 4 + ts.minute // 15) / 96
            week_phase = 2 * np.pi * i / (96 * 7)
            base = 850 * scale
            daily = 520 * scale * (np.sin(day_phase - 1.0) + 1.15)
            weekly = 180 * scale * (np.sin(week_phase) + 0.5)
            burst = 0
            if ts.hour in {9, 10, 20, 21} and rng.random() < 0.08:
                burst = rng.uniform(800, 2400) * scale
            requests = max(0, base + daily + weekly + burst + rng.normal(0, 110 * scale))
            if sparsity_mask[i]:
                requests *= rng.uniform(0.0, 0.12)

            bytes_mb = max(0, requests * rng.uniform(0.006, 0.012) + rng.normal(0, 1.8))
            err = np.clip(0.012 + requests / 105000 + rng.normal(0, 0.008), 0, 0.23)
            rows.append(
                {
                    "timestamp_utc": ts,
                    "series_id": endpoint,
                    "total_requests": requests,
                    "total_bytes_mb": bytes_mb,
                    "error_rate": err,
                }
            )
    return pd.DataFrame(rows)


def synthetic_leaderboard() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Naive-1", "total_requests", 975.3429, 2145.4818, 28.4927],
            ["Naive-96", "total_requests", 2357.2853, 4599.8537, 78.1027],
            ["XGBoost", "total_requests", 1811.9913, 3738.0432, 52.5117],
            ["iTransformer", "total_requests", 2176.1259, 2346.7925, 65.1629],
            ["PatchTST", "total_requests", 2050.0000, 2800.0000, 60.0000],
            ["Naive-1", "total_bytes_mb", 8.3204, 19.0202, 34.4099],
            ["Naive-96", "total_bytes_mb", 14.4748, 31.5633, 76.9756],
            ["XGBoost", "total_bytes_mb", 11.7994, 26.4307, 47.2803],
            ["iTransformer", "total_bytes_mb", 14.4086, 17.6396, 64.5648],
            ["PatchTST", "total_bytes_mb", 13.2000, 21.5000, 58.0000],
            ["Naive-1", "error_rate", 0.0338, 0.0930, 82.9672],
            ["Naive-96", "error_rate", 0.0353, 0.1017, 102.6092],
            ["XGBoost", "error_rate", 0.0322, 0.0952, 75.4639],
            ["iTransformer", "error_rate", 0.0327, 0.0616, 83.8693],
            ["PatchTST", "error_rate", 0.0325, 0.0700, 82.0000],
        ],
        columns=["model", "target", "MAE", "RMSE", "sMAPE"],
    )


def synthetic_detail(leaderboard: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in leaderboard.iterrows():
        for step in range(1, 9):
            growth = 0.82 + step * 0.055
            rows.append(
                {
                    "model": row["model"],
                    "target": row["target"],
                    "horizon_step": step,
                    "MAE": row["MAE"] * growth,
                    "RMSE": row["RMSE"] * growth,
                    "sMAPE": row["sMAPE"] * growth,
                }
            )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_data() -> DataBundle:
    source = "Du lieu demo noi suy"
    uses_demo_data = True
    if PANEL_PATH.exists():
        panel = normalize_panel(pd.read_parquet(PANEL_PATH))
        source = f"Artifact that: {PANEL_PATH.relative_to(ROOT)}"
        uses_demo_data = False
    else:
        panel = synthetic_panel()

    if H8_LEADERBOARD_PATH.exists():
        leaderboard = pd.read_csv(H8_LEADERBOARD_PATH)
    elif H1_LEADERBOARD_PATH.exists():
        leaderboard = pd.read_csv(H1_LEADERBOARD_PATH)
    else:
        leaderboard = synthetic_leaderboard()

    if H8_DETAIL_PATH.exists():
        detail = pd.read_csv(H8_DETAIL_PATH)
    else:
        detail = synthetic_detail(leaderboard)

    if PATCHTST_LEADERBOARD_PATH.exists():
        patch_lb = pd.read_csv(PATCHTST_LEADERBOARD_PATH)
        leaderboard = pd.concat([leaderboard, patch_lb], ignore_index=True)
        leaderboard = leaderboard.drop_duplicates(["model", "target"], keep="last")

    if PATCHTST_DETAIL_PATH.exists():
        patch_detail = pd.read_csv(PATCHTST_DETAIL_PATH)
        detail = pd.concat([detail, patch_detail], ignore_index=True)
        detail = detail.drop_duplicates(["model", "target", "horizon_step"], keep="last")

    return DataBundle(panel=panel, leaderboard=leaderboard, detail=detail, source_label=source, uses_demo_data=uses_demo_data)


def forecast_from_history(history: pd.DataFrame, target: str, model: str, horizon: int) -> pd.DataFrame:
    y = history[target].astype(float).to_numpy()
    idx = pd.date_range(history["timestamp_utc"].iloc[-1] + pd.Timedelta(minutes=15), periods=horizon, freq="15min")
    recent = y[-1]
    lag96 = y[-96:] if len(y) >= 96 else y

    if model == "Naive-1":
        pred = np.repeat(recent, horizon)
    elif model == "Naive-96":
        base = np.resize(lag96[:horizon], horizon)
        pred = base
    elif model == "XGBoost":
        rolling = pd.Series(y).rolling(12, min_periods=1).mean().iloc[-1]
        trend = (pd.Series(y).rolling(16, min_periods=2).mean().diff().iloc[-1] or 0) * np.arange(1, horizon + 1)
        pred = 0.58 * recent + 0.32 * rolling + 0.10 * np.resize(lag96[-horizon:], horizon) + trend
    elif model == "PatchTST":
        rolling = pd.Series(y).ewm(span=24, adjust=False).mean().iloc[-1]
        seasonal = pd.Series(np.resize(lag96[-horizon:], horizon)).rolling(3, min_periods=1).mean().to_numpy()
        pred = 0.32 * recent + 0.28 * rolling + 0.40 * seasonal
    else:
        rolling = pd.Series(y).ewm(span=18, adjust=False).mean().iloc[-1]
        seasonal = np.resize(lag96[-horizon:], horizon)
        pred = 0.45 * recent + 0.35 * rolling + 0.20 * seasonal

    if target == "error_rate":
        pred = np.clip(pred, 0, 1)
    else:
        pred = np.clip(pred, 0, None)

    return pd.DataFrame({"timestamp_utc": idx, "forecast": pred})


def metric_value(leaderboard: pd.DataFrame, model: str, target: str, metric: str) -> float | None:
    if not {"model", "target", metric}.issubset(leaderboard.columns):
        return None
    rows = leaderboard[(leaderboard["model"] == model) & (leaderboard["target"] == target)]
    if rows.empty:
        return None
    return float(rows.iloc[0][metric])


def format_value(value: float, target: str) -> str:
    if target == "error_rate":
        return f"{value * 100:.2f}%"
    if target == "total_bytes_mb":
        return f"{value:,.2f} MB"
    return f"{value:,.0f}"


def build_chart(history: pd.DataFrame, forecast: pd.DataFrame, target: str, model: str, forecast_label: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history["timestamp_utc"],
            y=history[target],
            mode="lines",
            name="Actual",
            line=dict(color="#2563eb", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["timestamp_utc"],
            y=forecast["forecast"],
            mode="lines+markers",
            name=forecast_label,
            line=dict(color="#dc2626", width=3, dash="dash"),
            marker=dict(size=6),
        )
    )
    fig.add_vline(x=history["timestamp_utc"].iloc[-1], line_width=1, line_dash="dot", line_color="#111827")
    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title="Time",
        yaxis_title=target,
        hovermode="x unified",
    )
    return fig


def replicas_for(load: float, capacity: float, safety_margin: float) -> int:
    if capacity <= 0:
        return 1
    return max(1, int(np.ceil(load * (1 + safety_margin / 100) / capacity)))


bundle = load_data()
panel = bundle.panel
leaderboard = bundle.leaderboard
detail = bundle.detail

st.title("Server Load Forecasting Demo")
st.caption("Dashboard demo cho du bao tai server va quyet dinh autoscaling dua tren forecast.")
if bundle.uses_demo_data:
    st.warning(
        "Dang chay bang du lieu demo noi suy. Duong forecast tren bieu do la approximation de minh hoa luong demo, "
        "khong phai output model that. Dat `data/` va `reports/` vao root de xem artifact that."
    )

with st.sidebar:
    st.header("Dieu khien demo")
    st.caption(bundle.source_label)

    endpoints = sorted(panel["series_id"].astype(str).unique())
    endpoint = st.selectbox("Endpoint group", endpoints, index=0 if "image" not in endpoints else endpoints.index("image"))
    target = st.selectbox("Target", TARGETS)

    models = sorted(leaderboard["model"].astype(str).unique()) if "model" in leaderboard.columns else ["Naive-1", "XGBoost", "iTransformer"]
    preferred = "iTransformer" if "iTransformer" in models else models[0]
    model = st.selectbox("Model", models, index=models.index(preferred))

    horizon_hours = st.select_slider("Forecast horizon", options=[2, 4, 8, 24], value=2)
    horizon = int(horizon_hours * 4)
    lookback_days = st.slider("History window hien thi", 1, 7, 3)

    st.divider()
    st.subheader("Autoscaling")
    default_capacity = 1000 if target == "total_requests" else 12 if target == "total_bytes_mb" else 0.08
    capacity = st.number_input("Capacity moi server / 15 phut", min_value=0.001, value=float(default_capacity), step=float(default_capacity) / 10)
    current_replicas = st.number_input("Replicas hien tai", min_value=1, max_value=100, value=3, step=1)
    safety_margin = st.slider("Safety margin (%)", 0, 100, 25)

endpoint_df = panel[panel["series_id"].astype(str) == endpoint].sort_values("timestamp_utc")
history_points = min(len(endpoint_df), lookback_days * 96)
history = endpoint_df.tail(history_points)
forecast = forecast_from_history(endpoint_df, target, model, horizon)
forecast_label = f"Demo forecast approximation - {model}" if bundle.uses_demo_data else f"Forecast approximation - {model}"

current_load = float(history[target].iloc[-1])
peak_forecast = float(forecast["forecast"].max())
recommended = replicas_for(peak_forecast, capacity, safety_margin)
delta = recommended - int(current_replicas)
status = "Scale Up" if delta > 0 else "Scale Down" if delta < 0 else "Normal"
risk = "Risk" if peak_forecast > current_replicas * capacity else "Safe"

mae = metric_value(leaderboard, model, target, "MAE")
rmse = metric_value(leaderboard, model, target, "RMSE")

cards = st.columns(5)
cards[0].metric("Current load", format_value(current_load, target))
cards[1].metric("Forecast peak", format_value(peak_forecast, target))
cards[2].metric("Recommended replicas", f"{recommended}", delta=f"{delta:+d}")
cards[3].metric("Action", status)
cards[4].metric("Risk", risk)

left, right = st.columns([0.68, 0.32], gap="large")

with left:
    st.subheader("Actual vs Forecast")
    st.plotly_chart(build_chart(history, forecast, target, model, forecast_label), use_container_width=True)

with right:
    st.subheader("Model snapshot")
    m1, m2 = st.columns(2)
    m1.metric("MAE", "-" if mae is None else f"{mae:,.4g}")
    m2.metric("RMSE", "-" if rmse is None else f"{rmse:,.4g}")

    st.markdown("**Autoscaling rule**")
    st.write(
        f"Can cu forecast peak va safety margin {safety_margin}%, he thong de xuat "
        f"{recommended} replicas cho `{endpoint}` / `{target}`."
    )
    if bundle.uses_demo_data:
        st.caption("Metric fallback lay theo bang tong hop trong notebook/slide; forecast line la mo phong giao dien.")

    if delta > 0:
        st.warning("Forecast vuot capacity hien tai. Demo de xuat scale up truoc khi tai tang.")
    elif delta < 0:
        st.info("Capacity hien tai cao hon nhu cau du bao. Co the scale down neu muon tiet kiem.")
    else:
        st.success("Capacity hien tai phu hop voi forecast.")

st.subheader("Leaderboard")
if {"model", "target", "MAE", "RMSE"}.issubset(leaderboard.columns):
    lb_view = leaderboard[leaderboard["target"] == target].copy()
    st.dataframe(lb_view.sort_values("MAE"), use_container_width=True, hide_index=True)
else:
    st.dataframe(leaderboard, use_container_width=True, hide_index=True)

st.subheader("Error degradation theo horizon")
if {"model", "target", "horizon_step", "MAE"}.issubset(detail.columns):
    detail_view = detail[detail["target"] == target].copy()
    fig = go.Figure()
    for name, group in detail_view.groupby("model"):
        fig.add_trace(
            go.Scatter(
                x=group["horizon_step"],
                y=group["MAE"],
                mode="lines+markers",
                name=str(name),
            )
        )
    fig.update_layout(
        height=310,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Horizon step",
        yaxis_title="MAE",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Chua co file detail theo horizon. Hay chay notebook ablation de sinh `reports/05_ablation_h8_detail.csv`.")

with st.expander("Nguon du lieu app dang tim"):
    st.code(
        "\n".join(
            [
                str(PANEL_PATH.relative_to(ROOT)),
                str(ITR_PRED_PATH.relative_to(ROOT)),
                str(H1_LEADERBOARD_PATH.relative_to(ROOT)),
                str(H8_LEADERBOARD_PATH.relative_to(ROOT)),
                str(H8_DETAIL_PATH.relative_to(ROOT)),
            ]
        )
    )
