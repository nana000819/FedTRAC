import os
import time
import numpy as np
import torch
import torch.nn as nn

from backbones import get_model
from evaluator.regression import RegressionEvaluator
from flutils.metrics_io import append_csv as append_metrics_csv

RUN_ID = time.strftime("%Y%m%d-%H%M%S")


class ServerBase:
    """Base FL server: client selection, broadcast, local update, aggregation, evaluation."""

    def __init__(self, algo_name, model_name, seq_len, pred_len,
                 clients, test_data, result_dir, save_dir,
                 lr=None, eval_gap=None,
                 early_stop_metric=None,
                 patience=None, min_delta=None,
                 region_id="", target="", device="cpu",
                 client_val_sets=None,
                 warmup_rounds=None, slow_eval_gap=None,
                 restore_best=None, logger=None,
                 loss_fn: nn.Module = None,
                 client_test_sets=None,
                 client_test_time=None,
                 select_num_clients=None,
                 select_seed=None,
                 target_scaler=None,
                 export_pred_clients=None,
                 export_all_pred_clients=False):

        self.algo_name = str(algo_name).lower()
        self.model_name = model_name
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.region_id = str(region_id)
        self.target = str(target)
        self.device = device
        self.logger = logger

        self.model_ctor = lambda: get_model(self.model_name, self.seq_len, self.pred_len)
        self.model = self.model_ctor().to(self.device)

        self.lr = float(lr)

        self.result_root = os.path.abspath(result_dir)
        self.run_id = RUN_ID
        self.result_dir = os.path.join(self.result_root, self.run_id)
        os.makedirs(self.result_dir, exist_ok=True)
        self.save_dir = os.path.abspath(save_dir)
        os.makedirs(self.save_dir, exist_ok=True)

        self.clients = clients
        self.select_num_clients = select_num_clients
        self.select_seed = select_seed
        self.test_data = test_data
        self.client_test_sets = client_test_sets or {}
        self.client_test_time = client_test_time or {}
        self.export_pred_clients = [str(x) for x in (export_pred_clients or [])]
        self.export_all_pred_clients = bool(export_all_pred_clients)
        self.loss_fn = loss_fn or nn.MSELoss()
        self.target_scaler = target_scaler
        self.evaluator = RegressionEvaluator(
            self.loss_fn,
            horizon=self.pred_len,
            target=self.target,
            target_scaler=getattr(self, "target_scaler", None),
        )

        self.client_val_sets = client_val_sets or {}
        self.val_concat = self.concat_sets(self.client_val_sets, self.seq_len, self.pred_len)

        self.eval_gap = max(1, int(eval_gap))
        self.warmup_rounds = int(warmup_rounds)
        self.slow_eval_gap = max(1, int(slow_eval_gap))
        self.early_stop_metric = str(early_stop_metric).lower()
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.restore_best = bool(restore_best)

        self.train_loss = []
        self.val_loss = []
        self.val_rmse = []
        self.val_mae = []
        self.best_metric = float("inf")
        self.no_improve = 0
        self.best_state = None
        self.best_round = None
        self.recorded_eval_rounds = []

        self.log(f"[ServerBase] algo={self.algo_name}, model={self.model_name}, "
                 f"region={self.region_id}, pred_len={self.pred_len}")

    # ---- utilities ----

    def log(self, msg):
        if self.logger:
            self.logger.info(msg)
        else:
            print(msg)

    @staticmethod
    def concat_sets(client_sets, seq_len, pred_len):
        if not client_sets:
            return (np.zeros((0, seq_len), dtype=float), np.zeros((0, pred_len), dtype=float))
        Xs, ys = [], []
        for X, y in client_sets.values():
            if len(X) == 0:
                continue
            Xs.append(X)
            ys.append(y)
        if not Xs:
            return (np.zeros((0, seq_len), dtype=float), np.zeros((0, pred_len), dtype=float))
        return (np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0))

    def pick_early_stop_value(self, stats: dict, avg_train_loss: float):
        m = self.early_stop_metric
        if m == "rmse":
            return float(stats.get("RMSE", float("nan")))
        if m == "mae":
            return float(stats.get("MAE", float("nan")))
        if m == "mse":
            return float(stats.get("MSE", float("nan")))
        return float(avg_train_loss)

    def get_export_client_ids(self):
        if self.export_all_pred_clients:
            return sorted(map(str, self.client_test_sets.keys()))
        return list(self.export_pred_clients)

    # ---- hooks for subclasses ----

    def on_round_start(self): pass

    def select_clients(self):
        return self.clients

    def client_update(self, selected_clients):
        raise NotImplementedError

    def aggregate(self, updates):
        raise NotImplementedError

    def broadcast(self, selected_clients):
        sd = self.model.state_dict()
        for c in selected_clients:
            c.set_global_weights(sd)

    # ---- evaluation ----

    def _eval_global_on_val(self):
        Xv, yv = self.val_concat
        stats = self.evaluator.test_metrics(self.model, (Xv, yv))
        self.val_rmse.append(float(stats.get("RMSE", float("nan"))))
        self.val_mae.append(float(stats.get("MAE", float("nan"))))
        self.val_loss.append(float(self.evaluator.client_avg_loss(
            self.model, {"__val__": (Xv, yv)}
        )))
        return stats

    # ---- training loop ----

    def should_eval(self, r, total):
        if r <= self.warmup_rounds:
            return (r % self.eval_gap == 0) or (r == total)
        return (r % self.slow_eval_gap == 0) or (r == total)

    def train(self, rounds):
        if len(self.clients) == 0:
            raise RuntimeError("No clients constructed. Check data split/region_id.")

        self.log(f"[ServerBase] train(): rounds={rounds}, #clients={len(self.clients)}")
        try:
            for r in range(1, rounds + 1):
                self.log(f"[Round {r}] start")

                selected = self.select_clients()
                self.broadcast(selected)

                updates = self.client_update(selected)
                self.aggregate(updates)

                avg_loss = self.avg_client_loss()
                self.train_loss.append(avg_loss)
                self.log(f"[Round {r}] avg_client_loss={avg_loss:.6f}")

                if self.should_eval(r, rounds):
                    stats_global = self._eval_global_on_val()
                    self.log(f"[Eval:val] Round {r}: RMSE={stats_global['RMSE']:.4f}, "
                             f"MAE={stats_global['MAE']:.4f}, MSE={stats_global['MSE']:.4f}")

                    metric_value = self.pick_early_stop_value(stats_global, avg_loss)
                    self.recorded_eval_rounds.append(r)

                    round_header = [
                        "round", "region_id", "target", "pred_len", "model", "algorithm",
                        "avg_client_loss", "val_loss", "RMSE", "MAE", "MSE", "MAPE", "RAE",
                        "best_metric_so_far", "no_improve",
                    ]
                    round_row = {
                        "round": int(r),
                        "region_id": self.region_id,
                        "target": self.target,
                        "pred_len": int(self.pred_len),
                        "model": self.model_name,
                        "algorithm": self.algo_name,
                        "avg_client_loss": float(avg_loss),
                        "val_loss": float(self.val_loss[-1]) if self.val_loss else float("nan"),
                        "RMSE": float(stats_global.get("RMSE", float("nan"))),
                        "MAE": float(stats_global.get("MAE", float("nan"))),
                        "MSE": float(stats_global.get("MSE", float("nan"))),
                        "MAPE": float(stats_global.get("MAPE", float("nan"))),
                        "RAE": float(stats_global.get("RAE", float("nan"))),
                        "best_metric_so_far": float(self.best_metric),
                        "no_improve": int(self.no_improve),
                    }
                    append_metrics_csv(
                        self.result_dir,
                        round_row,
                        name="round_metrics.csv",
                        header_order=round_header,
                        float_format="%.6f",
                    )

                    if not np.isnan(metric_value) and metric_value < self.best_metric - self.min_delta:
                        self.best_metric = metric_value
                        self.no_improve = 0
                        self.best_state = {
                            k: v.detach().cpu().clone()
                            for k, v in self.model.state_dict().items()
                        }
                        self.best_round = r
                        self.log(f"[Round {r}] new best -> {self.best_metric:.6f}")
                    else:
                        if not np.isnan(metric_value):
                            self.no_improve += 1
                            self.log(f"[Round {r}] no_improve={self.no_improve}/{self.patience} "
                                     f"(best={self.best_metric:.6f})")
                            if self.no_improve >= self.patience:
                                self.log(f"Early stopping at round {r}. "
                                         f"Best round={self.best_round}, metric={self.best_metric:.6f}")
                                break
                else:
                    self.log(f"[Round {r}] eval skipped")

        finally:
            if self.restore_best and self.best_state is not None:
                self.model.load_state_dict(self.best_state, strict=True)

            stats = self.evaluator.test_metrics(self.model, self.test_data)

            row = {
                "region_id": self.region_id,
                "target": self.target,
                "pred_len": self.pred_len,
                "model": self.model_name,
                "algorithm": self.algo_name,
                **stats,
            }
            self.evaluator.append_csv(row, self.result_dir)
            self.log(f"[ServerBase] Appended metrics to: "
                     f"{os.path.join(self.result_dir, 'evaluation_results.csv')}")

            export_client_ids = self.get_export_client_ids()
            if export_client_ids and self.client_test_sets and self.client_test_time:
                pred_rows = self.evaluator.collect_predictions(
                    self.model,
                    client_sets=self.client_test_sets,
                    client_time_map=self.client_test_time,
                    client_ids=export_client_ids,
                    device=self.device,
                    region_id=self.region_id,
                    target=self.target,
                    pred_len=self.pred_len,
                    model_name=self.model_name,
                    algorithm=self.algo_name,
                )
                if pred_rows:
                    self.evaluator.append_prediction_rows(pred_rows, self.result_dir)
                    self.log(f"[ServerBase] Appended prediction traces to: "
                             f"{os.path.join(self.result_dir, 'prediction_traces.csv')}")

            model_path = os.path.join(
                self.save_dir,
                f"{self.algo_name}_{self.model_name}_{self.target}"
                f"_region{self.region_id}_predlen{self.pred_len}.pt",
            )
            torch.save(self.model.state_dict(), model_path)
            self.log(f"[ServerBase] Saved model to: {model_path}")

    # ---- helpers ----

    def avg_client_loss(self):
        client_numpy = {
            c.id: (c.X.detach().cpu().numpy(), c.y.detach().cpu().numpy())
            for c in self.clients
        }
        return float(self.evaluator.client_avg_loss(self.model, client_numpy))
