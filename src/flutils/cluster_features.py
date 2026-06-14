import numpy as np


BEHAVIOR_CLUSTER_FEATURES = {"stat", "pattern_cosine"}
PARAM_VALUE_CLUSTER_FEATURES = {"param_value"}


def uses_behavior_feature(cluster_feature: str) -> bool:
    return str(cluster_feature) in BEHAVIOR_CLUSTER_FEATURES


def uses_param_value_feature(cluster_feature: str) -> bool:
    return str(cluster_feature) in PARAM_VALUE_CLUSTER_FEATURES


def state_value_vector(sd: dict):
    rows = []
    for key in sorted(sd.keys()):
        v = sd[key]
        if not hasattr(v, "detach"):
            continue
        if not getattr(v, "is_floating_point", lambda: False)():
            continue
        rows.append(v.detach().cpu().reshape(-1).numpy().astype(np.float64, copy=False))

    if not rows:
        return np.asarray([np.nan], dtype=np.float64)
    return np.concatenate(rows)


def client_series_matrix(client):
    x = client.X.detach().cpu().numpy() if hasattr(client.X, "detach") else np.asarray(client.X)
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return np.empty((0, 0), dtype=np.float64)
    if x.ndim == 1:
        return x.reshape(1, -1)
    return x.reshape(x.shape[0], -1)


def extract_stat_feature(client):
    mat = client_series_matrix(client)
    vals = mat.reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.full(11, np.nan, dtype=np.float64)

    pattern = np.nanmean(mat, axis=0) if mat.size else np.asarray([], dtype=np.float64)
    pattern = np.asarray(pattern, dtype=np.float64)
    if pattern.size and np.any(np.isfinite(pattern)):
        peak_idx = int(np.nanargmax(pattern))
        period = max(1, int(pattern.size))
        peak_angle = 2.0 * np.pi * peak_idx / period
        peak_sin = float(np.sin(peak_angle))
        peak_cos = float(np.cos(peak_angle))
    else:
        peak_sin = float("nan")
        peak_cos = float("nan")

    mean_v = float(np.mean(vals))
    max_v = float(np.max(vals))
    return np.asarray([
        mean_v,
        float(np.std(vals)),
        float(np.min(vals)),
        max_v,
        float(np.percentile(vals, 25)),
        float(np.percentile(vals, 50)),
        float(np.percentile(vals, 75)),
        float(np.mean(vals <= 1e-6)),
        float(max_v / (mean_v + 1e-8)),
        peak_sin,
        peak_cos,
    ], dtype=np.float64)


def extract_pattern_feature(client):
    mat = client_series_matrix(client)
    if mat.size == 0:
        return np.asarray([np.nan], dtype=np.float64)
    return np.nanmean(mat, axis=0).astype(np.float64)


def stack_feature_rows(rows):
    rows = [np.asarray(r, dtype=np.float64).reshape(-1) for r in rows]
    if not rows:
        return np.empty((0, 0), dtype=np.float64)
    width = max((r.size for r in rows), default=0)
    X = np.full((len(rows), width), np.nan, dtype=np.float64)
    for i, row in enumerate(rows):
        if row.size:
            X[i, :row.size] = row
    return X


def fill_nan_columns(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.size == 0:
        return X
    col_mean = np.nanmean(X, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    return np.where(np.isnan(X), col_mean[None, :], X)


def zscore(X):
    X = fill_nan_columns(X)
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    return (X - mu) / (sd + 1e-8)


def l2_normalize(X):
    X = fill_nan_columns(X)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (norm + 1e-12)


def kmeans_1d(values, k, iters=25):
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    k = max(1, min(int(k), n))
    if k == 1:
        return [0] * n
    centers = np.quantile(x, np.linspace(0, 1, k))
    for _ in range(iters):
        lab = np.argmin(np.abs(x[:, None] - centers[None, :]), axis=1)
        new_centers = centers.copy()
        for j in range(k):
            m = (lab == j)
            if np.any(m):
                new_centers[j] = float(np.mean(x[m]))
        if np.max(np.abs(new_centers - centers)) < 1e-12:
            break
        centers = new_centers
    return lab.tolist()


def kmeans_nd(X, k, iters=50):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n = X.shape[0]
    k = max(1, min(int(k), n))
    if k == 1:
        return [0] * n

    order = np.argsort(np.linalg.norm(X, axis=1))
    init_idx = np.linspace(0, n - 1, k).round().astype(int)
    centers = X[order[init_idx]].copy()

    for _ in range(iters):
        dist2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        lab = np.argmin(dist2, axis=1)
        new_centers = centers.copy()
        for j in range(k):
            m = (lab == j)
            if np.any(m):
                new_centers[j] = np.mean(X[m], axis=0)
        if np.max(np.abs(new_centers - centers)) < 1e-10:
            break
        centers = new_centers
    return lab.tolist()


def cluster_by_feature(clients, features, k):
    vals = np.asarray(features, dtype=np.float64)
    if np.all(np.isnan(vals)):
        C = max(1, min(k, len(clients)))
        clusters = {i: [] for i in range(C)}
        for i, c in enumerate(clients):
            clusters[i % C].append(c)
        return clusters

    vals = fill_nan_columns(vals)
    if vals.ndim == 1 or vals.shape[1] == 1:
        labels = np.asarray(kmeans_1d(vals.reshape(-1).tolist(), k), dtype=int)
    else:
        labels = np.asarray(kmeans_nd(vals, k), dtype=int)

    uniq_labels = sorted(set(labels.tolist()))
    label2new = {lab: i for i, lab in enumerate(uniq_labels)}

    clusters = {i: [] for i in range(len(uniq_labels))}
    for c, lab in zip(clients, labels):
        clusters[label2new[int(lab)]].append(c)
    return clusters


def build_behavior_feature_matrix(clients, cluster_feature: str):
    if cluster_feature == "stat":
        rows = stack_feature_rows(extract_stat_feature(c) for c in clients)
        return zscore(rows)
    if cluster_feature == "pattern_cosine":
        rows = stack_feature_rows(extract_pattern_feature(c) for c in clients)
        return l2_normalize(rows)
    raise ValueError(f"Unsupported behavior cluster_feature: {cluster_feature}")
