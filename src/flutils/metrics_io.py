"""Metric statistics and CSV writing utilities."""
import os
import math
import pandas as pd
import numpy as np
from typing import List, Tuple, Any, Dict, Optional


# ==================== Core metric computation ====================

def metrics(test_pre, test_real, args=None, *, eps=2e-2, return_percent=False, rae_eps=1e-12):
    """Compute MSE, RMSE, MAPE, RAE, MAE between predictions and ground truth.

    Returns [mse, rmse, mape, rae, mae].
    """
    y    = np.asarray(test_real, dtype=float).ravel()
    yhat = np.asarray(test_pre,  dtype=float).ravel()

    err  = np.abs(yhat - y)
    mae  = float(np.mean(err))
    mse  = float(np.mean((yhat - y) ** 2))
    rmse = float(np.sqrt(mse))

    denom_mape = np.clip(np.abs(y), eps, None)
    mape = float(np.mean(err / denom_mape))
    if return_percent:
        mape *= 100.0

    rae_den = float(np.sum(np.abs(y - y.mean())))
    rae = float(err.sum() / rae_den) if rae_den > rae_eps else float("nan")

    return [mse, rmse, mape, rae, mae]


# ==================== Metric row builders ====================

def round_metric_row_min(
    *,
    round_no: int,
    agg_type: str,
    model_variant: str,
    stats: dict,
    region_id: str,
    target: str,
    pred_len: int,
    model_name: str
) -> Dict[str, Any]:
    """
    Build one metric row dict for round_metrics.csv.

    Args:
        round_no: round index
        agg_type: aggregation type (e.g. "avg")
        model_variant: model variant ("local", "personalized", "global", etc.)
        stats: metric dict {"MSE": ..., "RMSE": ..., ...}
        region_id: region ID
        target: target variable
        pred_len: prediction horizon
        model_name: model name

    Returns:
        dict with all column values
    """
    def f(key):
        v = stats.get(key, float("nan")) if isinstance(stats, dict) else float("nan")
        return float(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else float("nan")

    return {
        "round": int(round_no),
        "agg_type": str(agg_type),
        "variant": str(model_variant),
        "region_id": str(region_id),
        "target": str(target),
        "pred_len": int(pred_len),
        "model": str(model_name),
        "MSE": f("MSE"),
        "RMSE": f("RMSE"),
        "MAPE": f("MAPE"),
        "RAE": f("RAE"),
        "MAE": f("MAE"),
    }


def build_metric_row(
    *,
    region_id: str,
    target: str,
    pred_len: int,
    model_name: str,
    algorithm: str,
    stats: dict
) -> Dict[str, Any]:
    """
    Build one metric row dict for evaluation_results.csv.

    Args:
        region_id: region ID
        target: target variable
        pred_len: prediction horizon
        model_name: model name
        algorithm: algorithm name
        stats: metric dict {"MSE": ..., "RMSE": ..., ...}

    Returns:
        dict with all column values
    """
    def f(key):
        v = stats.get(key, float("nan"))
        return float(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else float("nan")

    return {
        "region_id": region_id,
        "target": target,
        "pred_len": pred_len,
        "model": model_name,
        "algorithm": algorithm,
        "MSE": f("MSE"),
        "RMSE": f("RMSE"),
        "MAPE": f("MAPE"),
        "RAE": f("RAE"),
        "MAE": f("MAE"),
    }


# ==================== CSV writers ====================

def append_round_metrics_csv(
    result_dir: str,
    rows: List[dict],
    filename: str = "round_metrics.csv"
):
    """
    Append rows to round_metrics.csv, creating the file if it does not exist.

    Args:
        result_dir: output directory path
        rows: list of row dicts to write
        filename: CSV filename (default: "round_metrics.csv")
    """
    os.makedirs(result_dir, exist_ok=True)
    path = os.path.join(result_dir, filename)

    df_new = pd.DataFrame(rows)

    write_header = not os.path.exists(path)
    df_new.to_csv(path, mode='a', header=write_header, index=False, float_format="%.6f")


def append_per_client_metrics_csv(
    result_dir: str,
    round_no: int,
    agg_type: str,
    per_client_local: Optional[List[Tuple]] = None,
    per_client_personal: Optional[List[Tuple]] = None,
    per_client_global: Optional[List[Tuple]] = None,
    filename: str = "per_client_metrics.csv"
):
    """
    Write per-client detailed metrics to CSV.

    Args:
        result_dir: output directory path
        round_no: round index
        agg_type: aggregation type (e.g. "avg")
        per_client_local: List[Tuple[cid, n, rmse, mae, mape, mse, rae]], optional
        per_client_personal: List[Tuple[cid, n, rmse, mae, mape, mse, rae]], optional
        per_client_global: List[Tuple[cid, n, rmse, mae, mape, mse, rae]], optional
        filename: CSV filename (default: "per_client_metrics.csv")
    """
    os.makedirs(result_dir, exist_ok=True)
    path = os.path.join(result_dir, filename)

    rows = []

    if per_client_local:
        for cid, n, rmse, mae, mape, mse, rae in per_client_local:
            rows.append({
                "round": int(round_no),
                "agg_type": str(agg_type),
                "model_variant": "local",
                "client_id": str(cid),
                "n_samples": int(n),
                "RMSE": float(rmse),
                "MAE": float(mae),
                "MAPE": float(mape),
                "MSE": float(mse),
                "RAE": float(rae)
            })

    if per_client_personal:
        for cid, n, rmse, mae, mape, mse, rae in per_client_personal:
            rows.append({
                "round": int(round_no),
                "agg_type": str(agg_type),
                "model_variant": "personalized",
                "client_id": str(cid),
                "n_samples": int(n),
                "RMSE": float(rmse),
                "MAE": float(mae),
                "MAPE": float(mape),
                "MSE": float(mse),
                "RAE": float(rae)
            })

    if per_client_global:
        for cid, n, rmse, mae, mape, mse, rae in per_client_global:
            rows.append({
                "round": int(round_no),
                "agg_type": str(agg_type),
                "model_variant": "global",
                "client_id": str(cid),
                "n_samples": int(n),
                "RMSE": float(rmse),
                "MAE": float(mae),
                "MAPE": float(mape),
                "MSE": float(mse),
                "RAE": float(rae)
            })

    if rows:
        df_new = pd.DataFrame(rows)
        write_header = not os.path.exists(path)
        df_new.to_csv(path, mode='a', header=write_header, index=False, float_format="%.6f")


def append_csv(
    result_dir: str,
    row: dict,
    name: str = "evaluation_results.csv",
    header_order: Optional[List[str]] = None,
    float_format: str = "%.4f"
):
    """
    Append one metric row to a CSV file, creating it with a header if needed.
    Column order follows header_order if provided, otherwise row.keys().

    Args:
        result_dir: output directory path
        row: row dict to write
        name: CSV filename (default: "evaluation_results.csv")
        header_order: column order; if None, uses row.keys()
        float_format: float format string (default: "%.4f")
    """
    os.makedirs(result_dir, exist_ok=True)
    path = os.path.join(result_dir, name)

    if header_order is None:
        header_order = list(row.keys())
    else:
        row = {k: row.get(k, float("nan")) for k in header_order}

    df = pd.DataFrame([row], columns=header_order)

    write_header = not os.path.exists(path)
    df.to_csv(path, mode='a', header=write_header, index=False, float_format=float_format)


# ==================== Statistical computation ====================

def compute_median_metrics(
    per_client_list: List[Tuple[Any, int, float, float, float, float, float]],
    average: str = "micro"
) -> Dict[str, float]:
    """
    Compute median metrics over the given client list (sorted by RMSE).

    Args:
        per_client_list: List[Tuple[cid, n, rmse, mae, mape, mse, rae]]
        average: "micro" (sample-weighted) or "macro" (equal-weighted) when
                 the median falls between two clients.

    Returns:
        dict: {"MSE": ..., "RMSE": ..., "MAE": ..., "MAPE": ..., "RAE": ...}
    """
    if not per_client_list:
        return {k: float("nan") for k in ["MSE", "RMSE", "MAE", "MAPE", "RAE"]}

    sorted_list = sorted(per_client_list, key=lambda x: x[2])  # sort by rmse

    n_clients = len(sorted_list)
    mid_idx = n_clients // 2

    if n_clients % 2 == 1:
        median_client = sorted_list[mid_idx]
        return {
            "MSE": float(median_client[5]),
            "RMSE": float(median_client[2]),
            "MAE": float(median_client[3]),
            "MAPE": float(median_client[4]),
            "RAE": float(median_client[6])
        }
    else:
        client1 = sorted_list[mid_idx - 1]
        client2 = sorted_list[mid_idx]

        if average.lower() == "micro":
            total_samples = client1[1] + client2[1]
            if total_samples == 0:
                return {k: float("nan") for k in ["MSE", "RMSE", "MAE", "MAPE", "RAE"]}

            w1 = client1[1] / total_samples
            w2 = client2[1] / total_samples

            return {
                "MSE": float(client1[5] * w1 + client2[5] * w2),
                "RMSE": float(client1[2] * w1 + client2[2] * w2),
                "MAE": float(client1[3] * w1 + client2[3] * w2),
                "MAPE": float(client1[4] * w1 + client2[4] * w2),
                "RAE": float(client1[6] * w1 + client2[6] * w2)
            }
        else:
            return {
                "MSE": float((client1[5] + client2[5]) / 2),
                "RMSE": float((client1[2] + client2[2]) / 2),
                "MAE": float((client1[3] + client2[3]) / 2),
                "MAPE": float((client1[4] + client2[4]) / 2),
                "RAE": float((client1[6] + client2[6]) / 2)
            }


def merge_micro_stats(parts: List[Tuple[dict, int]]) -> dict | None:
    """
    Weighted micro-average of metric dicts.
    parts: [(stats_dict, n_samples), ...]
    Returns None if no valid parts.
    """
    parts = [(st, int(n)) for st, n in parts if st and int(n) > 0]
    if not parts:
        return None
    keys = ["MSE", "MAE", "MAPE", "RAE"]
    num = {k: 0.0 for k in keys}
    den = {k: 0 for k in keys}
    for st, n in parts:
        for k in keys:
            v = st.get(k, float("nan"))
            if v == v:  # not NaN
                num[k] += float(v) * n
                den[k] += n
    out = {k: (num[k] / den[k] if den[k] else float("nan")) for k in keys}
    out["RMSE"] = float(math.sqrt(out["MSE"])) if out["MSE"] == out["MSE"] else float("nan")
    return out


def compute_worst10_metrics(
    per_client_list: List[Tuple[Any, int, float, float, float, float, float]],
    average: str = "micro"
) -> Dict[str, float]:
    """
    Compute metrics for the worst-performing 10% of clients (by RMSE).

    Args:
        per_client_list: List[Tuple[cid, n, rmse, mae, mape, mse, rae]]
        average: "micro" (sample-weighted) or "macro" (equal-weighted)

    Returns:
        dict: {"MSE": ..., "RMSE": ..., "MAE": ..., "MAPE": ..., "RAE": ...}
    """
    if not per_client_list:
        return {k: float("nan") for k in ["MSE", "RMSE", "MAE", "MAPE", "RAE"]}

    sorted_list = sorted(per_client_list, key=lambda x: x[2], reverse=True)

    worst10_count = max(1, int(len(sorted_list) * 0.1))
    worst10_list = sorted_list[:worst10_count]

    if average.lower() == "micro":
        total_samples = sum(item[1] for item in worst10_list)
        if total_samples == 0:
            return {k: float("nan") for k in ["MSE", "RMSE", "MAE", "MAPE", "RAE"]}

        return {
            "MSE": float(sum(item[5] * item[1] for item in worst10_list) / total_samples),
            "RMSE": float(sum(item[2] * item[1] for item in worst10_list) / total_samples),
            "MAE": float(sum(item[3] * item[1] for item in worst10_list) / total_samples),
            "MAPE": float(sum(item[4] * item[1] for item in worst10_list) / total_samples),
            "RAE": float(sum(item[6] * item[1] for item in worst10_list) / total_samples)
        }
    else:
        return {
            "MSE": float(np.mean([item[5] for item in worst10_list])),
            "RMSE": float(np.mean([item[2] for item in worst10_list])),
            "MAE": float(np.mean([item[3] for item in worst10_list])),
            "MAPE": float(np.mean([item[4] for item in worst10_list])),
            "RAE": float(np.mean([item[6] for item in worst10_list]))
        }
