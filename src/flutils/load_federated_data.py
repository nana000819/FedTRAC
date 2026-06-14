from pathlib import Path
import os

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve()
PROJECT_ROOT = Path(os.getenv("URBANEV_ROOT", str(HERE.parents[2]))).expanduser().resolve()
REGION_ROOT = PROJECT_ROOT / "data-region"


def _parse_time_column(raw_time):
    raw_time = pd.Series(raw_time).astype(str).str.strip()

    parsed_time = pd.to_datetime(
        raw_time,
        format="%d/%m/%Y %H:%M",
        errors="coerce",
    )

    mask = parsed_time.isna()
    if mask.any():
        parsed_time.loc[mask] = pd.to_datetime(
            raw_time.loc[mask],
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce",
        )

    return parsed_time


def _build_windows(series, seq_len, pred_len):
    series = np.nan_to_num(np.asarray(series, dtype=float), nan=0.0)
    n = len(series) - seq_len - pred_len + 1
    if n <= 0:
        return np.zeros((0, seq_len), dtype=float), np.zeros((0, pred_len), dtype=float)

    x_list, y_list = [], []
    for start in range(n):
        x_list.append(series[start : start + seq_len])
        y_list.append(series[start + seq_len : start + seq_len + pred_len])
    return np.asarray(x_list, dtype=float), np.asarray(y_list, dtype=float)


def _build_window_target_times(times, seq_len, pred_len):
    times = _parse_time_column(times)
    n = len(times) - seq_len - pred_len + 1
    if n <= 0:
        return np.array([], dtype="datetime64[ns]")
    idx = np.arange(seq_len + pred_len - 1, seq_len + pred_len - 1 + n)
    return times.iloc[idx].to_numpy()


def _split_indices(n, val_ratio, test_ratio, split_mode, rng):
    test_size = int(test_ratio * n)
    val_size = int(val_ratio * n)
    train_size = max(n - val_size - test_size, 0)

    if split_mode == "chrono":
        train_idx = np.arange(0, train_size)
        val_idx = np.arange(train_size, train_size + val_size)
        test_idx = np.arange(train_size + val_size, n)
    else:
        idx = rng.permutation(n)
        train_idx = idx[:train_size]
        val_idx = idx[train_size : train_size + val_size]
        test_idx = idx[train_size + val_size :]
    return train_idx, val_idx, test_idx


def _concat_or_empty(arrays, width):
    if arrays:
        return np.concatenate(arrays, axis=0)
    return np.zeros((0, width), dtype=float)


def _slice_df_by_days(df, days=None, mode="last"):
    """
    Trim a raw DataFrame to the specified number of days.
    The first column is assumed to be the time column.
    days=None means no trimming.
    """
    if days is None:
        return df

    if df.empty:
        return df

    time_col = df.columns[0]

    out = df.copy()
    out[time_col] = _parse_time_column(out[time_col])
    out = out.dropna(subset=[time_col]).sort_values(time_col)

    if out.empty:
        return out

    if mode == "last":
        end_time = out[time_col].max()
        start_time = end_time - pd.Timedelta(days=days)
        out = out[out[time_col] >= start_time]
    elif mode == "first":
        start_time = out[time_col].min()
        end_time = start_time + pd.Timedelta(days=days)
        out = out[out[time_col] <= end_time]
    else:
        raise ValueError(f"Unsupported data_mode={mode!r}, expected 'first' or 'last'")

    return out.reset_index(drop=True)


def _load_series_map(target, data_level, region_id=None, region_ids=None, data_days=None, data_mode="last"):
    level = str(data_level or "region").strip().lower()
    if level == "region":
        if region_id is None:
            raise ValueError("region_id is required when data_level='region'")
        csv_path = REGION_ROOT / str(region_id) / f"{target}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Data file not found: {csv_path}")
        df = pd.read_csv(csv_path).rename(columns=lambda c: str(c))
        df = _slice_df_by_days(df, days=data_days, mode=data_mode)

        client_ids = [str(c) for c in df.columns[1:]]
        if not client_ids:
            raise ValueError(f"No station columns found in {csv_path}")
        series_map = {cid: df[cid].fillna(0).to_numpy() for cid in client_ids}
        parsed_time = _parse_time_column(df.iloc[:, 0]).to_numpy()
        time_map = {cid: parsed_time.copy() for cid in client_ids}
        return series_map, time_map, f"region={region_id}"

    if level == "city":
        csv_path = PROJECT_ROOT / "data" / f"{target}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Global data file not found: {csv_path}")
        df = pd.read_csv(csv_path).rename(columns=lambda c: str(c))
        df = _slice_df_by_days(df, days=data_days, mode=data_mode)

        all_ids = [str(c) for c in df.columns[1:]]
        if not all_ids:
            raise ValueError(f"No region columns found in {csv_path}")

        if region_ids:
            requested = [str(r) for r in region_ids]
            missing = sorted(set(requested) - set(all_ids))
            if missing:
                print(f"[load_federated_data] missing regions in source data: {missing}")
            client_ids = [cid for cid in requested if cid in all_ids]
        else:
            client_ids = all_ids

        if not client_ids:
            raise ValueError("No regions selected for city-level data.")
        series_map = {cid: df[cid].fillna(0).to_numpy() for cid in client_ids}
        parsed_time = _parse_time_column(df.iloc[:, 0]).to_numpy()
        time_map = {cid: parsed_time.copy() for cid in client_ids}
        return series_map, time_map, f"regions={len(client_ids)} (city)"

    raise ValueError(f"Unsupported data_level={data_level!r}")


def load_federated_data(
    region_id,
    target,
    seq_len,
    pred_len,
    val_ratio,
    test_ratio,
    baseline_ratio,
    split_mode,
    seed,
    algo=None,
    *,
    data_level="region",
    region_ids=None,
    use_baseline=None,
    data_days=None,
    data_mode="last",
    return_time_map=False,
):
    """
    Load region-level or city-level FL data.

    Returns:
        ((client_train, client_val, client_test),
         (baseline_X, baseline_y, baseline_ids),
         (X_val_all, y_val_all, val_ids),
         (X_test_all, y_test_all, test_ids))
    """
    if not (0 < val_ratio < 1 and 0 < test_ratio < 1 and val_ratio + test_ratio < 1):
        raise ValueError("val_ratio and test_ratio must be in (0, 1), and val_ratio + test_ratio < 1")

    if use_baseline is None:
        use_baseline = str(algo).lower() == "fltrust" and baseline_ratio > 0

    rng = np.random.RandomState(seed)
    series_map, time_map, scope_desc = _load_series_map(
        target=target,
        data_level=data_level,
        region_id=region_id,
        region_ids=region_ids,
        data_days=data_days,
        data_mode=data_mode,
    )
    client_ids = list(series_map.keys())
    print(f"[DEBUG] load_federated_data scope={scope_desc}, clients={client_ids}")

    train_samples = 0
    for cid in client_ids:
        x_all, _ = _build_windows(series_map[cid], seq_len, pred_len)
        n = len(x_all)
        if n == 0:
            continue
        train_idx, _, _ = _split_indices(n, val_ratio, test_ratio, split_mode, rng)
        train_samples += len(train_idx)

    baseline_target = int(train_samples * baseline_ratio) if use_baseline else 0
    baseline_count = 0

    client_train, client_val, client_test = {}, {}, {}
    client_val_time, client_test_time = {}, {}
    baseline_x_parts, baseline_y_parts, baseline_ids = [], [], []
    val_x_parts, val_y_parts, val_ids = [], [], []
    test_x_parts, test_y_parts, test_ids = [], [], []

    for cid in client_ids:
        x_all, y_all = _build_windows(series_map[cid], seq_len, pred_len)
        t_all = _build_window_target_times(time_map[cid], seq_len, pred_len)
        if len(x_all) == 0:
            continue

        train_idx, val_idx, test_idx = _split_indices(len(x_all), val_ratio, test_ratio, split_mode, rng)
        x_tr, y_tr = x_all[train_idx], y_all[train_idx]
        x_va, y_va = x_all[val_idx], y_all[val_idx]
        x_te, y_te = x_all[test_idx], y_all[test_idx]

        if use_baseline and baseline_count < baseline_target and len(x_tr) > 0:
            need = baseline_target - baseline_count
            take = min(need, len(x_tr))
            chosen = rng.choice(len(x_tr), size=take, replace=False)
            if take > 0:
                baseline_x_parts.append(x_tr[chosen])
                baseline_y_parts.append(y_tr[chosen])
                baseline_ids.extend([cid] * take)
                keep_mask = np.ones(len(x_tr), dtype=bool)
                keep_mask[chosen] = False
                x_tr, y_tr = x_tr[keep_mask], y_tr[keep_mask]
                baseline_count += take

        if len(x_tr) > 0:
            client_train[str(cid)] = (x_tr, y_tr)
        if len(x_va) > 0:
            client_val[str(cid)] = (x_va, y_va)
            client_val_time[str(cid)] = t_all[val_idx]
            val_x_parts.append(x_va)
            val_y_parts.append(y_va)
            val_ids.extend([cid] * len(x_va))
        if len(x_te) > 0:
            client_test[str(cid)] = (x_te, y_te)
            client_test_time[str(cid)] = t_all[test_idx]
            test_x_parts.append(x_te)
            test_y_parts.append(y_te)
            test_ids.extend([cid] * len(x_te))

    baseline_x = _concat_or_empty(baseline_x_parts, seq_len)
    baseline_y = _concat_or_empty(baseline_y_parts, pred_len)
    x_val_all = _concat_or_empty(val_x_parts, seq_len)
    y_val_all = _concat_or_empty(val_y_parts, pred_len)
    x_test_all = _concat_or_empty(test_x_parts, seq_len)
    y_test_all = _concat_or_empty(test_y_parts, pred_len)

    if use_baseline:
        print(f" Baseline samples: {baseline_x.shape[0]}")
        ratio = baseline_x.shape[0] / max(train_samples, 1)
        print(f"({ratio:.2%} of total training data; mode={split_mode})")
    else:
        print(" Baseline disabled")

    print(f" Unified val  samples: {x_val_all.shape[0]} (mode={split_mode})")
    print(f" Unified test samples: {x_test_all.shape[0]} (mode={split_mode})")
    print(f"[DEBUG] client_test non-empty clients: {len(client_test)}")

    base_ret = (
        (client_train, client_val, client_test),
        (baseline_x, baseline_y, np.asarray(baseline_ids, dtype=str)),
        (x_val_all, y_val_all, np.asarray(val_ids, dtype=str)),
        (x_test_all, y_test_all, np.asarray(test_ids, dtype=str)),
    )
    if return_time_map:
        return base_ret + ({
            "client_val_time": client_val_time,
            "client_test_time": client_test_time,
        },)
    return base_ret
