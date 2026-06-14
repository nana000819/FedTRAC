import os
from typing import Dict, Tuple, List, Any
import torch
import pandas as pd
import numpy as np
from flutils.metrics_io import metrics


class RegressionEvaluator:
    def __init__(self, loss_fn, horizon: int, target: str = "", target_scaler=None):
        self.loss_fn = loss_fn
        self.horizon = int(horizon)
        self.target = str(target or "").lower()
        self.target_scaler = target_scaler

    @staticmethod
    def select_horizon(a: torch.Tensor, h: int) -> torch.Tensor:
        """Extract step h (1-based) from multi-step output/labels."""
        if a.ndim >= 2 and a.shape[-1] >= h:
            return a[..., h - 1]
        return a

    @staticmethod
    def flatten_eval_tensor(a: torch.Tensor) -> torch.Tensor:
        return a.reshape(-1)

    @staticmethod
    def ensure_input_tensor(X, device) -> torch.Tensor:
        """Normalize input: [B, seq] -> [B, 1, seq]; [B, N, seq] unchanged."""
        X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
        if X_t.ndim == 2:
            X_t = X_t.unsqueeze(1)
        return X_t

    @staticmethod
    def forward(model, x):
        """Compatible with both forward(x) and forward(x, 'None') signatures."""
        try:
            return model(x)
        except TypeError:
            return model(x, 'None')

    @staticmethod
    def to_float(v):
        try:
            if isinstance(v, torch.Tensor):
                return float(v.detach().cpu().item())
        except Exception:
            pass
        try:
            return float(v)
        except Exception:
            return float("nan")

    def inverse_transform_if_needed(self, arr):
        if self.target_scaler is None or self.target not in {"duration", "volume"}:
            return arr
        arr = np.asarray(arr, dtype=np.float64)
        return self.target_scaler.inverse_transform(arr.reshape(-1, 1)).reshape(arr.shape)

    def maybe_inverse_pair(self, pred_np, y_np):
        return self.inverse_transform_if_needed(pred_np), self.inverse_transform_if_needed(y_np)

    # ---- Training loss ----
    def client_avg_loss(self, model, client_numpy_or_tensor_dict: Dict[Any, Tuple]) -> float:
        total, n = 0.0, 0
        model.eval()
        dev = next(model.parameters()).device
        with torch.no_grad():
            for X, y in client_numpy_or_tensor_dict.values():
                X_t = self.ensure_input_tensor(X, dev)
                y_t = torch.as_tensor(y, dtype=torch.float32, device=dev)
                pred = self.forward(model, X_t)
                total += self.loss_fn(pred, y_t).item() * y_t.shape[0]
                n += y_t.shape[0]
        return total / max(n, 1)

    # ---- Single-dataset evaluation ----
    def test_metrics(self, model, test_data: Tuple) -> Dict[str, float]:
        X, y = test_data
        dev = next(model.parameters()).device
        X_t = self.ensure_input_tensor(X, dev)
        with torch.no_grad():
            preds = self.forward(model, X_t)
        y_true = torch.as_tensor(y, dtype=torch.float32, device=dev)
        preds_h  = self.select_horizon(preds,  self.horizon)
        y_true_h = self.select_horizon(y_true, self.horizon)
        p1d = self.flatten_eval_tensor(preds_h).detach().cpu().numpy().astype(np.float64)
        y1d = self.flatten_eval_tensor(y_true_h).detach().cpu().numpy().astype(np.float64)
        p1d, y1d = self.maybe_inverse_pair(p1d, y1d)
        mse, rmse, mape, rae, mae = metrics(test_pre=p1d, test_real=y1d, args=None)
        return {"MSE": mse, "RMSE": rmse, "MAPE": mape, "RAE": rae, "MAE": mae}

    # ---- CSV writer ----
    def append_csv(self, row: dict, result_dir: str, name: str = "evaluation_results.csv",
                   header_order: list = None, float_format: str = "%.4f"):
        from flutils.metrics_io import append_csv as _append_csv
        _append_csv(result_dir, row, name=name, header_order=header_order, float_format=float_format)

    def append_prediction_rows(self, rows: List[dict], result_dir: str,
                               name: str = "prediction_traces.csv"):
        if not rows:
            return
        path = os.path.join(result_dir, name)
        df = pd.DataFrame(rows)
        df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)

    def collect_predictions(
        self, model, client_sets, client_time_map, client_ids, device, *,
        region_id, target, pred_len, model_name, algorithm,
    ) -> List[dict]:
        rows = []
        model.eval()
        if next(model.parameters()).device != torch.device(device):
            model = model.to(device)
        with torch.no_grad():
            for cid in client_ids:
                cid = str(cid)
                if cid not in client_sets or cid not in client_time_map:
                    continue
                Xc, yc = client_sets[cid]
                if len(np.asarray(Xc)) == 0:
                    continue
                tc = pd.to_datetime(pd.Series(client_time_map[cid]), errors="coerce")
                X_t = self.ensure_input_tensor(Xc, device)
                y_t = torch.as_tensor(yc, dtype=torch.float32, device=device)
                pv = self.select_horizon(self.forward(model, X_t), self.horizon)
                y_t = self.select_horizon(y_t, self.horizon)
                p1d = self.flatten_eval_tensor(pv).detach().cpu().numpy().astype(np.float64)
                y1d = self.flatten_eval_tensor(y_t).detach().cpu().numpy().astype(np.float64)
                p1d, y1d = self.maybe_inverse_pair(p1d, y1d)
                for i in range(min(len(tc), len(p1d), len(y1d))):
                    t = tc.iloc[i]
                    rows.append({
                        "region_id": str(region_id), "target": str(target),
                        "pred_len": int(pred_len), "model": str(model_name),
                        "algorithm": str(algorithm), "client_id": cid,
                        "time": ("" if pd.isna(t) else pd.Timestamp(t).isoformat()),
                        "sample_idx": int(i),
                        "y_true": float(y1d[i]), "y_pred": float(p1d[i]),
                    })
        return rows
