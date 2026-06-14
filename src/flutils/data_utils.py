import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from flutils.load_federated_data import load_federated_data
from flutils.normalizers import normalize_dataset


HERE = Path(__file__).resolve()
PROJECT_ROOT = Path(os.getenv("URBANEV_ROOT", str(HERE.parents[2]))).expanduser().resolve()
DATA_DIR = PROJECT_ROOT / "data"
INF_PATH = DATA_DIR / "inf.csv"
STATION_INFO_PATH = DATA_DIR / "station_information.csv"


def load_region_pile_info():
    if not STATION_INFO_PATH.exists():
        raise FileNotFoundError(f"station_information.csv not found: {STATION_INFO_PATH}")
    if not INF_PATH.exists():
        raise FileNotFoundError(f"inf.csv not found: {INF_PATH}")

    valid_regions = (
        pd.read_csv(INF_PATH, dtype=str)["TAZID"]
        .astype(str).str.strip().str.replace(r"\.0$", "", regex=True).tolist()
    )
    info_df = pd.read_csv(STATION_INFO_PATH, dtype={"station_id": str, "TAZID": str})
    info_df = info_df.dropna(subset=["TAZID"])
    info_df["station_id"] = info_df["station_id"].str.strip()
    info_df["TAZID"] = info_df["TAZID"].str.strip().str.replace(r"\.0$", "", regex=True)
    info_df = info_df[info_df["TAZID"].isin(valid_regions)]
    info_df["charge_count"] = pd.to_numeric(info_df["charge_count"], errors="coerce").fillna(0).astype(int)

    pile_counts, station_detail = {}, {}
    for row in info_df.itertuples(index=False):
        rid, sid, cc = str(row.TAZID), str(row.station_id), int(row.charge_count)
        pile_counts[rid] = pile_counts.get(rid, 0) + cc
        station_detail.setdefault(rid, {})[sid] = cc

    print(f"Loaded pile info for {len(pile_counts)} regions (filtered by inf.csv).")
    print(f"Sample region pile counts: {dict(list(pile_counts.items())[:5])}")
    return pile_counts, station_detail


def select_h_array(y, h: int, keepdim: bool = False):
    if not hasattr(y, "ndim") or y.ndim < 2:
        return y
    y = np.asarray(y)
    if not 1 <= h <= y.shape[-1]:
        raise ValueError(f"h={h} out of range for pred_len={y.shape[-1]}")
    return np.take(y, [h - 1], axis=-1) if keepdim else np.take(y, h - 1, axis=-1)


def select_h_dict(data: Dict, h: int, keepdim: bool = False):
    return {
        str(cid): (x, select_h_array(y, h, keepdim=keepdim) if hasattr(y, "ndim") and y.ndim >= 2 else y)
        for cid, (x, y) in data.items()
    }


def filter_empty_clients(client_data):
    return {str(cid): (x, y) for cid, (x, y) in (client_data or {}).items() if len(y) > 0}


def apply_global_iqr_clipping(client_data_train, baseline_x, baseline_y, *, factor=1.5):
    lower, upper, all_y = _iqr_bounds(client_data_train, baseline_y, factor)
    if lower is None:
        return client_data_train, baseline_x, baseline_y, None

    clipped_train, total_clipped_y, total_train_points = {}, 0, 0
    for cid, (x, y) in (client_data_train or {}).items():
        y_arr = np.asarray(y, dtype=float).copy()
        total_clipped_y += int(np.sum((y_arr < lower) | (y_arr > upper)))
        total_train_points += int(y_arr.size)
        clipped_train[str(cid)] = (np.asarray(x, dtype=float).copy(), np.clip(y_arr, lower, upper))

    clipped_baseline_y, baseline_clipped_y = baseline_y, 0
    clipped_baseline_x = baseline_x
    if baseline_y is not None:
        by = np.asarray(baseline_y, dtype=float).copy()
        baseline_clipped_y = int(np.sum((by < lower) | (by > upper)))
        clipped_baseline_y = np.clip(by, lower, upper)
        clipped_baseline_x = np.asarray(baseline_x, dtype=float).copy() if baseline_x is not None else baseline_x

    q1 = float(np.percentile(all_y, 25))
    q3 = float(np.percentile(all_y, 75))
    stats = dict(q1=q1, q3=q3, iqr=q3 - q1, lower=lower, upper=upper,
                 train_points=total_train_points, train_y_clipped=total_clipped_y,
                 baseline_y_clipped=baseline_clipped_y)
    return clipped_train, clipped_baseline_x, clipped_baseline_y, stats


def apply_global_iqr_dropping(client_data_train, baseline_x, baseline_y, *, factor=1.5):
    lower, upper, all_y = _iqr_bounds(client_data_train, baseline_y, factor)
    if lower is None:
        return client_data_train, baseline_x, baseline_y, None

    kept_train, total_samples, dropped_samples = {}, 0, 0
    for cid, (x, y) in (client_data_train or {}).items():
        x_arr, y_arr = np.asarray(x, dtype=float).copy(), np.asarray(y, dtype=float).copy()
        total_samples += len(y_arr)
        if y_arr.size == 0:
            kept_train[str(cid)] = (x_arr, y_arr)
            continue
        mask = (np.all((y_arr >= lower) & (y_arr <= upper), axis=tuple(range(1, y_arr.ndim)))
                if y_arr.ndim > 1 else ((y_arr >= lower) & (y_arr <= upper)))
        mask = np.asarray(mask, dtype=bool)
        dropped_samples += int(mask.size - np.sum(mask))
        kept_train[str(cid)] = (x_arr[mask], y_arr[mask])

    kept_bx, kept_by = baseline_x, baseline_y
    baseline_total, baseline_dropped = 0, 0
    if baseline_y is not None:
        bx = np.asarray(baseline_x, dtype=float).copy() if baseline_x is not None else baseline_x
        by = np.asarray(baseline_y, dtype=float).copy()
        baseline_total = len(by)
        if by.size > 0:
            mask = (np.all((by >= lower) & (by <= upper), axis=tuple(range(1, by.ndim)))
                    if by.ndim > 1 else ((by >= lower) & (by <= upper)))
            mask = np.asarray(mask, dtype=bool)
            baseline_dropped = int(mask.size - np.sum(mask))
            kept_by, kept_bx = by[mask], (bx[mask] if bx is not None else bx)
        else:
            kept_by, kept_bx = by, bx

    q1 = float(np.percentile(all_y, 25))
    q3 = float(np.percentile(all_y, 75))
    stats = dict(q1=q1, q3=q3, iqr=q3 - q1, lower=lower, upper=upper,
                 train_samples=total_samples, train_samples_dropped=dropped_samples,
                 baseline_samples=baseline_total, baseline_samples_dropped=baseline_dropped)
    return kept_train, kept_bx, kept_by, stats


def _all_y_values(client_data_train, baseline_y):
    values = []
    for _, (_, y) in (client_data_train or {}).items():
        y = np.asarray(y, dtype=float)
        if y.size > 0:
            values.append(y.reshape(-1))
    if baseline_y is not None:
        by = np.asarray(baseline_y, dtype=float)
        if by.size > 0:
            values.append(by.reshape(-1))
    if not values:
        return np.array([])
    all_y = np.concatenate(values)
    return all_y[np.isfinite(all_y)]


def _iqr_bounds(client_data_train, baseline_y, factor):
    """Return (lower, upper, all_y) or (None, None, None) if insufficient data."""
    all_y = _all_y_values(client_data_train, baseline_y)
    if all_y.size == 0:
        return None, None, None
    q1 = float(np.percentile(all_y, 25))
    q3 = float(np.percentile(all_y, 75))
    iqr = q3 - q1
    return float(q1 - factor * iqr), float(q3 + factor * iqr), all_y


def _apply_outlier_filter(client_tr, baseline_x, baseline_y, *,
                          target, outlier_mode, iqr_factor, region_label, logger):
    """Apply IQR-based outlier filtering; only active for target=volume."""
    if str(target).lower() != "volume" or str(outlier_mode).lower() not in {"iqr_clip", "iqr_drop"}:
        return client_tr, baseline_x, baseline_y

    if str(outlier_mode).lower() == "iqr_clip":
        client_tr, baseline_x, baseline_y, stats = apply_global_iqr_clipping(
            client_tr, baseline_x, baseline_y, factor=iqr_factor)
        if logger and stats:
            logger.info(
                "[IQR] region=%s target=%s mode=global_iqr_clip factor=%.3f "
                "lower=%.6f upper=%.6f train_y_clipped=%d/%d baseline_y_clipped=%d",
                region_label, target, float(iqr_factor),
                stats["lower"], stats["upper"],
                stats["train_y_clipped"], stats["train_points"], stats["baseline_y_clipped"],
            )
    else:
        client_tr, baseline_x, baseline_y, stats = apply_global_iqr_dropping(
            client_tr, baseline_x, baseline_y, factor=iqr_factor)
        if logger and stats:
            logger.info(
                "[IQR] region=%s target=%s mode=global_iqr_drop factor=%.3f "
                "lower=%.6f upper=%.6f train_samples_dropped=%d/%d baseline_samples_dropped=%d/%d",
                region_label, target, float(iqr_factor),
                stats["lower"], stats["upper"],
                stats["train_samples_dropped"], stats["train_samples"],
                stats["baseline_samples_dropped"], stats["baseline_samples"],
            )
    return client_tr, baseline_x, baseline_y


def _normalize_split(client_tr, baseline_x, baseline_y, baseline_ids,
                     test_x, test_y, test_ids, client_val, client_test,
                     *, target, station_detail, region_id, granularity, pile_counts):
    norm = normalize_dataset(
        client_data_train=client_tr,
        baseline_X=baseline_x, baseline_y=baseline_y, baseline_stations=baseline_ids,
        test_data=(test_x, test_y), test_stations=test_ids,
        client_data_val=client_val, client_data_test=client_test,
        target=target, station_detail=station_detail,
        region_id=region_id, granularity=granularity, pile_counts=pile_counts,
    )
    return (norm.client_train, norm.baseline_x, norm.baseline_y,
            norm.test_x, norm.test_y,
            norm.client_val, norm.client_test, norm.get_scaler())


def _finalize_dataset(region_label, client_tr, client_val, client_test,
                      baseline_x, baseline_y, test_x, test_y,
                      pred_len, target_scaler=None):
    client_tr = filter_empty_clients(client_tr)
    if not client_tr:
        return None
    return {
        "region_label": str(region_label),
        "client_tr": client_tr,
        "client_val": client_val,
        "client_test": client_test,
        "baseline": (baseline_x, baseline_y),
        "test": (test_x, test_y),
        "target_scaler": target_scaler,
    }


def _iter_region_ids(data_level, region_ids, pile_counts):
    if str(data_level).lower() != "region":
        return None
    if region_ids:
        requested = [str(r) for r in region_ids]
        return [rid for rid in requested if pile_counts.get(rid, 0) > 0]
    return sorted(str(rid) for rid, cnt in pile_counts.items() if cnt > 0)


def prepare_federated_datasets(
    *, target, seq_len, pred_len, val_ratio, test_ratio, split_mode, seed,
    data_level, region_ids, pile_counts, station_detail,
    logger=None, data_days=None, data_mode="last",
    outlier_mode="none", iqr_factor=1.5,
):
    """
    data_days: None to use all data, or an integer number of days.
    data_mode: "first" or "last" when data_days is set.
    """
    datasets = []
    level = str(data_level).strip().lower()

    if level == "region":
        for region_id in _iter_region_ids(level, region_ids, pile_counts):
            (client_tr, client_val, client_test), \
            (baseline_x, baseline_y, baseline_ids), _, \
            (test_x, test_y, test_ids), time_maps = load_federated_data(
                region_id=region_id, target=target, seq_len=seq_len, pred_len=pred_len,
                val_ratio=val_ratio, test_ratio=test_ratio, baseline_ratio=0.0,
                split_mode=split_mode, seed=seed, data_level="region",
                use_baseline=False, data_days=data_days, data_mode=data_mode,
                return_time_map=True,
            )
            client_tr, baseline_x, baseline_y = _apply_outlier_filter(
                client_tr, baseline_x, baseline_y,
                target=target, outlier_mode=outlier_mode, iqr_factor=iqr_factor,
                region_label=region_id, logger=logger,
            )
            client_tr, baseline_x, baseline_y, test_x, test_y, client_val, client_test, target_scaler = \
                _normalize_split(client_tr, baseline_x, baseline_y, baseline_ids,
                                 test_x, test_y, test_ids, client_val, client_test,
                                 target=target, station_detail=station_detail,
                                 region_id=region_id, granularity="station",
                                 pile_counts=pile_counts)

            dataset = _finalize_dataset(region_id, client_tr, client_val, client_test,
                                        baseline_x, baseline_y, test_x, test_y,
                                        pred_len, target_scaler)
            if dataset is None:
                if logger:
                    logger.warning("[Driver] no trainable clients for region=%s, H=%d; skip.", region_id, pred_len)
                continue
            if logger:
                logger.info("[DEBUG] region=%s clients: %s", region_id,
                            ", ".join(sorted(map(str, dataset["client_tr"].keys()))))
            dataset["client_test_time"] = time_maps.get("client_test_time", {})
            datasets.append(dataset)
        return datasets

    if level == "city":
        (client_tr, client_val, client_test), \
        (baseline_x, baseline_y, baseline_ids), _, \
        (test_x, test_y, test_ids), time_maps = load_federated_data(
            region_id=None, target=target, seq_len=seq_len, pred_len=pred_len,
            val_ratio=val_ratio, test_ratio=test_ratio, baseline_ratio=0.0,
            split_mode=split_mode, seed=seed, data_level="city",
            region_ids=region_ids, use_baseline=False,
            data_days=data_days, data_mode=data_mode, return_time_map=True,
        )
        client_tr, baseline_x, baseline_y = _apply_outlier_filter(
            client_tr, baseline_x, baseline_y,
            target=target, outlier_mode=outlier_mode, iqr_factor=iqr_factor,
            region_label="city", logger=logger,
        )
        client_tr, baseline_x, baseline_y, test_x, test_y, client_val, client_test, target_scaler = \
            _normalize_split(client_tr, baseline_x, baseline_y, baseline_ids,
                             test_x, test_y, test_ids, client_val, client_test,
                             target=target, station_detail=station_detail,
                             region_id=None, granularity="region",
                             pile_counts=pile_counts)

        dataset = _finalize_dataset("city", client_tr, client_val, client_test,
                                    baseline_x, baseline_y, test_x, test_y,
                                    pred_len, target_scaler)
        if dataset is None:
            if logger:
                logger.warning("[Driver] no trainable city-level clients for H=%d; skip.", pred_len)
            return []
        if logger:
            logger.info("[DEBUG] city clients: %s",
                        ", ".join(sorted(map(str, dataset["client_tr"].keys()))))
        dataset["client_test_time"] = time_maps.get("client_test_time", {})
        return [dataset]

    raise ValueError(f"Unsupported data_level: {data_level}")
