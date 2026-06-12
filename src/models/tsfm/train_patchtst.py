from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from neuralforecast import NeuralForecast
from neuralforecast.models import PatchTST


TARGETS = ("total_requests", "total_bytes_mb", "error_rate")
MODEL_NAME = "PatchTST"


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    denom = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(200.0 * np.abs(y_pred - y_true) / denom))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(np.square(err)))),
        "sMAPE": smape(y_true, y_pred),
    }


def target_from_uid(uid: str) -> str:
    for target in TARGETS:
        if uid.endswith(target):
            return target
    return "unknown"


def load_long_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing input data: {path}. Run the preprocessing/iTransformer notebook first "
            "to create data/processed/top5_long_15uid.parquet."
        )

    df = pd.read_parquet(path)
    required = {"unique_id", "ds", "y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    df = df[["unique_id", "ds", "y"]].copy()
    df["ds"] = pd.to_datetime(df["ds"], utc=True)
    df["y"] = df["y"].astype(float)
    return df.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def split_by_time(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if not 0 < train_frac < 1:
        raise ValueError("--train-frac must be between 0 and 1.")
    if not 0 < val_frac < 1:
        raise ValueError("--val-frac must be between 0 and 1.")
    if train_frac + val_frac >= 1:
        raise ValueError("--train-frac + --val-frac must be < 1.")

    timestamps = pd.Index(sorted(df["ds"].unique()))
    if len(timestamps) < 32:
        raise ValueError(f"Need more timestamps for train/val/test split, got {len(timestamps)}.")

    train_end_idx = max(0, int(len(timestamps) * train_frac) - 1)
    val_end_idx = max(train_end_idx + 1, int(len(timestamps) * (train_frac + val_frac)) - 1)
    if val_end_idx >= len(timestamps) - 1:
        val_end_idx = len(timestamps) - 2

    train_end = timestamps[train_end_idx]
    val_end = timestamps[val_end_idx]
    test_start = timestamps[val_end_idx + 1]

    train_df = df[df["ds"] <= train_end].copy()
    val_df = df[(df["ds"] > train_end) & (df["ds"] <= val_end)].copy()
    test_df = df[df["ds"] >= test_start].copy()

    meta = {
        "n_timestamps": int(len(timestamps)),
        "train_end": str(train_end),
        "val_end": str(val_end),
        "test_start": str(test_start),
        "val_size": int(val_df["ds"].nunique()),
        "test_size": int(test_df["ds"].nunique()),
    }
    return train_df, val_df, test_df, meta


def patchtst_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "h": args.horizon,
        "input_size": args.input_size,
        "encoder_layers": 2,
        "n_heads": 4,
        "hidden_size": 128,
        "linear_hidden_size": 256,
        "patch_len": args.patch_len,
        "stride": args.stride,
        "dropout": 0.15,
        "fc_dropout": 0.15,
        "revin": True,
        "revin_affine": False,
        "revin_subtract_last": True,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "scaler_type": "standard",
        "val_check_steps": 50,
        "early_stop_patience_steps": args.early_stop_patience_steps,
        "batch_size": args.batch_size,
        "valid_batch_size": args.batch_size,
        "windows_batch_size": args.windows_batch_size,
        "inference_windows_batch_size": args.windows_batch_size,
        "random_seed": args.seed,
        "enable_progress_bar": args.progress,
        "enable_model_summary": False,
        "accelerator": "cpu",
        "devices": 1,
        "alias": MODEL_NAME,
    }

    if args.profile == "h100_boosted":
        cfg.update(
            {
                "encoder_layers": 3,
                "n_heads": 8,
                "hidden_size": 256,
                "linear_hidden_size": 512,
                "dropout": 0.1,
                "fc_dropout": 0.1,
                "max_steps": max(args.max_steps, 1500),
                "batch_size": max(args.batch_size, 256),
                "valid_batch_size": max(args.batch_size, 256),
                "windows_batch_size": max(args.windows_batch_size, 1024),
                "inference_windows_batch_size": max(args.windows_batch_size, 1024),
            }
        )

    if args.accelerator == "auto":
        if torch.cuda.is_available():
            cfg["accelerator"] = "gpu"
            cfg["precision"] = "16-mixed"
    else:
        cfg["accelerator"] = args.accelerator
        if args.accelerator == "gpu":
            cfg["precision"] = "16-mixed"

    return cfg


def prepare_predictions(cv: pd.DataFrame) -> pd.DataFrame:
    pred_cols = [c for c in cv.columns if c not in {"unique_id", "ds", "cutoff", "y"}]
    if not pred_cols:
        raise ValueError("NeuralForecast cross_validation output has no prediction column.")

    pred = cv.rename(columns={pred_cols[0]: "y_hat"})[["unique_id", "cutoff", "ds", "y", "y_hat"]].copy()
    pred["target"] = pred["unique_id"].map(target_from_uid)
    pred["horizon_step"] = (
        pred.sort_values(["unique_id", "cutoff", "ds"])
        .groupby(["unique_id", "cutoff"], observed=True)
        .cumcount()
        + 1
    )
    return pred.sort_values(["unique_id", "cutoff", "ds"]).reset_index(drop=True)


def evaluate_predictions(
    pred: pd.DataFrame,
    peak_quantile: float,
    capacity_per_replica: float,
    safety_margin: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    ops_rows = []

    for (target, step), group in pred.groupby(["target", "horizon_step"], observed=True):
        y_true = group["y"].to_numpy(dtype=float)
        y_hat = group["y_hat"].to_numpy(dtype=float)
        rows.append({"model": MODEL_NAME, "target": target, "horizon_step": int(step), **regression_metrics(y_true, y_hat)})

    for target, group in pred.groupby("target", observed=True):
        y_true = group["y"].to_numpy(dtype=float)
        y_hat = group["y_hat"].to_numpy(dtype=float)
        peak_threshold = float(np.quantile(y_true, peak_quantile))
        peak_mask = y_true >= peak_threshold

        row = {
            "model": MODEL_NAME,
            "target": target,
            "under_forecast_rate": float(np.mean(y_hat < y_true)),
            "over_forecast_rate": float(np.mean(y_hat > y_true)),
            "peak_threshold": peak_threshold,
            "peak_MAE": float(np.mean(np.abs(y_hat[peak_mask] - y_true[peak_mask]))) if np.any(peak_mask) else math.nan,
        }

        if target == "total_requests" and capacity_per_replica > 0:
            actual_replicas = np.ceil(y_true / capacity_per_replica)
            pred_replicas = np.ceil((y_hat * safety_margin) / capacity_per_replica)
            row.update(
                {
                    "capacity_per_replica": float(capacity_per_replica),
                    "safety_margin": float(safety_margin),
                    "replica_decision_MAE": float(np.mean(np.abs(pred_replicas - actual_replicas))),
                    "under_provision_rate": float(np.mean(pred_replicas < actual_replicas)),
                    "over_provision_rate": float(np.mean(pred_replicas > actual_replicas)),
                }
            )

        ops_rows.append(row)

    detail = pd.DataFrame(rows).sort_values(["target", "horizon_step"]).reset_index(drop=True)
    ops = pd.DataFrame(ops_rows).sort_values(["target"]).reset_index(drop=True)
    return detail, ops


def df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"

    formatted = df.copy()
    for col in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[col]):
            formatted[col] = formatted[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.6g}")
        else:
            formatted[col] = formatted[col].map(lambda x: "" if pd.isna(x) else str(x))

    headers = [str(c) for c in formatted.columns]
    rows = formatted.astype(str).values.tolist()
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]

    def render_row(values: list[str]) -> str:
        return "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(values)) + " |"

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([render_row(headers), separator, *(render_row(row) for row in rows)])


def write_report(
    report_path: Path,
    leaderboard: pd.DataFrame,
    ops: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    lines = [
        "# PatchTST h=8 experiment",
        "",
        "PatchTST is added as a Transformer baseline that uses temporal patches to learn longer seasonal patterns.",
        "",
        "## Config",
        "",
        "```json",
        json.dumps(summary, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Forecast metrics",
        "",
        df_to_markdown(leaderboard),
        "",
        "## Autoscaling-oriented metrics",
        "",
        df_to_markdown(ops),
        "",
        "## Reading guide",
        "",
        "- Compare MAE with XGBoost to check average point accuracy.",
        "- Compare RMSE with iTransformer to check large-error control.",
        "- Use under-provision and replica-decision metrics when judging autoscaling behavior.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate PatchTST on the server-load long-format panel.")
    parser.add_argument("--data-path", type=Path, default=Path("data/processed/top5_long_15uid.parquet"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--input-size", type=int, default=192)
    parser.add_argument("--patch-len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--profile", choices=["local_safe", "h100_boosted"], default="local_safe")
    parser.add_argument("--accelerator", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--early-stop-patience-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--windows-batch-size", type=int, default=512)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--peak-quantile", type=float, default=0.90)
    parser.add_argument("--capacity-per-replica", type=float, default=1000.0)
    parser.add_argument("--safety-margin", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    long_df = load_long_df(args.data_path)
    train_df, val_df, test_df, split_meta = split_by_time(long_df, args.train_frac, args.val_frac)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True).sort_values(["unique_id", "ds"])
    full_df = pd.concat([train_val_df, test_df], ignore_index=True).sort_values(["unique_id", "ds"])

    cfg = patchtst_config(args)
    model = PatchTST(**cfg)
    nf = NeuralForecast(models=[model], freq="15min")

    started = time.time()
    nf.fit(df=train_val_df, val_size=split_meta["val_size"], verbose=False)
    train_seconds = time.time() - started

    cv = nf.cross_validation(
        df=full_df,
        n_windows=None,
        val_size=0,
        test_size=split_meta["test_size"],
        step_size=1,
        refit=False,
        use_fitted=True,
        verbose=False,
    )

    pred = prepare_predictions(cv)
    detail, ops = evaluate_predictions(
        pred=pred,
        peak_quantile=args.peak_quantile,
        capacity_per_replica=args.capacity_per_replica,
        safety_margin=args.safety_margin,
    )
    leaderboard = (
        detail.groupby(["model", "target"], as_index=False)[["MAE", "RMSE", "sMAPE"]]
        .mean()
        .sort_values(["target", "MAE"])
        .reset_index(drop=True)
    )

    pred_path = args.reports_dir / "06_patchtst_predictions.csv"
    detail_path = args.reports_dir / "06_patchtst_detail.csv"
    leaderboard_path = args.reports_dir / "06_patchtst_leaderboard.csv"
    ops_path = args.reports_dir / "06_patchtst_autoscaling_metrics.csv"
    summary_path = args.reports_dir / "06_patchtst_run_summary.json"
    report_path = args.reports_dir / "06_patchtst_results.md"

    pred.to_csv(pred_path, index=False, encoding="utf-8")
    detail.to_csv(detail_path, index=False, encoding="utf-8")
    leaderboard.to_csv(leaderboard_path, index=False, encoding="utf-8")
    ops.to_csv(ops_path, index=False, encoding="utf-8")

    summary = {
        "model": MODEL_NAME,
        "profile": args.profile,
        "data_path": str(args.data_path),
        "n_unique_id": int(long_df["unique_id"].nunique()),
        "horizon": int(args.horizon),
        "input_size": int(args.input_size),
        "patch_len": int(args.patch_len),
        "stride": int(args.stride),
        "train_seconds": float(train_seconds),
        "split": split_meta,
        "config": {k: str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v for k, v in cfg.items()},
        "outputs": {
            "predictions": str(pred_path),
            "detail": str(detail_path),
            "leaderboard": str(leaderboard_path),
            "autoscaling_metrics": str(ops_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(report_path, leaderboard, ops, summary)

    print("PatchTST experiment complete.")
    print(f"Leaderboard: {leaderboard_path}")
    print(leaderboard.to_string(index=False))
    print(f"Autoscaling metrics: {ops_path}")


if __name__ == "__main__":
    main()
