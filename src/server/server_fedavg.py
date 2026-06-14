import os
import csv

from .server_base import ServerBase
from client.client_fedavg import ClientAVG
from flutils.updates import sd_average


class FedAvgServer(ServerBase):
    def __init__(self, **kwargs):
        super().__init__(algo_name="fedavg", **kwargs)
        self.client_val_curves = {}   # {cid: [(round, rmse), ...]}

    def client_update(self, selected):
        updates = []
        for c in selected:
            c.train()
            updates.append(({k: v.cpu() for k, v in c.model.state_dict().items()},
                            c.num_samples))
        return updates

    def aggregate(self, updates):
        sds = [sd for sd, _ in updates]
        ws  = [n  for _,  n in updates]
        total = sum(ws) + 1e-12
        new_sd = sd_average(sds, [w / total for w in ws])
        self.model.load_state_dict(new_sd, strict=True)

    def _eval_global_on_val(self):
        stats_global = super()._eval_global_on_val()

        # Record per-client val RMSE for analysis
        current_round = len(self.train_loss)
        for cid, ds in self.client_val_sets.items():
            if ds is None:
                continue
            Xv, yv = ds
            if Xv is None or yv is None or len(yv) == 0:
                continue
            stats = self.evaluator.test_metrics(self.model, (Xv, yv))
            self.client_val_curves.setdefault(str(cid), []).append(
                (current_round, float(stats.get("RMSE", float("nan"))))
            )

        return stats_global

    def _dump_client_curve_csv(self):
        if not self.client_val_curves:
            return
        out_path = os.path.join(self.result_dir, "fedavg_client_val_curves.csv")
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["client_id", "round", "val_rmse"])
            for cid, pts in self.client_val_curves.items():
                for r, rmse in pts:
                    writer.writerow([cid, r, rmse])
        self.log(f"[FedAvg] Client validation curves saved to: {out_path}")

    def train(self, rounds):
        super().train(rounds)
        self._dump_client_curve_csv()

    @staticmethod
    def build_clients(client_data_dict, model_ctor, loss_fn, optimizer_ctor,
                      device, local_epochs, batch_size, lr, **kwargs):
        return [
            ClientAVG(
                cid=str(cid),
                model_ctor=model_ctor,
                loss_fn=loss_fn,
                optimizer_ctor=lambda params, lr=lr: optimizer_ctor(params, lr),
                X=X, y=y,
                device=device,
                local_epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
            )
            for cid, (X, y) in client_data_dict.items()
        ]
