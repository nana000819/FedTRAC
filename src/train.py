import argparse
import logging
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, ".."))

from flutils.logger import setup_logger
from flutils.data_utils import load_region_pile_info, prepare_federated_datasets
from backbones import get_model

from server.server_base import RUN_ID
from server.server_fedavg import FedAvgServer
from server.server_fedtrac import FedTRACServer

ALGO2SERVER = {
    "fedavg":  FedAvgServer,
    "fedtrac": FedTRACServer,
}
SUPPORTED_MODELS = ["fcnn", "lstm"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(device: str) -> str:
    if device.lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def make_optimizer(name, params, lr, weight_decay, momentum, betas, eps, amsgrad):
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(
            params, lr=lr, weight_decay=weight_decay,
            momentum=momentum, nesterov=momentum > 0,
        )
    if name == "adam":
        return torch.optim.Adam(
            params, lr=lr, weight_decay=weight_decay,
            betas=tuple(betas), eps=eps, amsgrad=amsgrad,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            params, lr=lr, weight_decay=weight_decay,
            betas=tuple(betas), eps=eps, amsgrad=amsgrad,
        )
    if name == "rmsprop":
        return torch.optim.RMSprop(
            params, lr=lr, weight_decay=weight_decay, momentum=momentum,
        )
    raise ValueError(f"Unknown optimizer: {name}")


def parse_args():
    p = argparse.ArgumentParser("FedTRAC training")

    # ---- algorithm & model ----
    p.add_argument("--algos", type=str, nargs="+", default=["fedtrac"],
                   choices=list(ALGO2SERVER))
    p.add_argument("--models", type=str, nargs="+", default=["fcnn"],
                   choices=SUPPORTED_MODELS)

    # ---- data ----
    p.add_argument("--target", type=str, default="occupancy")
    p.add_argument("--seq_len", type=int, default=12)
    p.add_argument("--pred_lens", type=int, nargs="+", default=[3])
    p.add_argument("--region_ids", type=str, nargs="+", default=None)
    p.add_argument("--data_level", type=str, default="city",
                   choices=["region", "city"])
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--test_ratio", type=float, default=0.2)
    p.add_argument("--split_mode", type=str, default="chrono",
                   choices=["chrono", "random"])
    p.add_argument("--data_days", type=int, default=None,
                   help="Use only the first/last N days of data; None = use all")
    p.add_argument("--data_mode", type=str, default="first",
                   choices=["first", "last"])
    p.add_argument("--outlier_mode", type=str, default="none",
                   choices=["none", "iqr_clip", "iqr_drop"])
    p.add_argument("--iqr_factor", type=float, default=1.5)

    # ---- training ----
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--local_epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--optimizer", type=str, default="adam",
                   choices=["sgd", "adam", "adamw", "rmsprop"])
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--momentum", type=float, default=0.0)
    p.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--amsgrad", action="store_true", default=False)
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # ---- evaluation & early stopping ----
    p.add_argument("--eval_gap", type=int, default=5)
    p.add_argument("--warmup_rounds", type=int, default=0)
    p.add_argument("--slow_eval_gap", type=int, default=1)
    p.add_argument("--restore_best", action="store_true", default=True)
    p.add_argument("--patience", type=int, default=999)
    p.add_argument("--min_delta", type=float, default=1e-4)

    # ---- FedTRAC clustering ----
    p.add_argument("--cluster_k", type=int, default=50)
    p.add_argument("--cluster_every", type=int, default=10)
    p.add_argument("--cluster_feature", type=str, default="delta_rmse",
                   choices=["delta_rmse", "param_value",
                            "stat", "pattern_cosine"])
    p.add_argument("--cluster_agg_mode", type=str, default="partial",
                   choices=["partial", "full"],
                   help="'partial' keeps head weights local; 'full' aggregates the entire model")
    p.add_argument("--exit_delta_threshold", type=float, default=2e-3)
    p.add_argument("--exit_patience", type=int, default=5)
    p.add_argument("--budget_M", type=int, default=27500)
    p.add_argument("--cluster_threshold", type=float, default=0.068)

    # ---- output ----
    p.add_argument("--root_dir", type=str, default=PROJECT_ROOT)
    p.add_argument("--result_dir", type=str, default="results")
    p.add_argument("--save_dir", type=str, default="saved_models")
    p.add_argument("--export_pred_clients", type=str, nargs="+", default=None)
    p.add_argument("--export_all_pred_clients", action="store_true", default=False)
    p.add_argument("--export_client_metrics", action="store_true",
                   help="Export per-client test metrics to client_results.csv")

    # ---- misc ----
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--select_num_clients", type=int, default=None)
    p.add_argument("--select_seed", type=int, default=None)
    p.add_argument("--log_level", type=str, default="info",
                   choices=["debug", "info", "warning", "error", "critical"])

    return p.parse_args()


def build_clients(server_cls, args, model_name, pred_len, client_tr, device):
    return server_cls.build_clients(
        client_data_dict=client_tr,
        model_ctor=lambda: get_model(model_name, args.seq_len, pred_len),
        loss_fn=torch.nn.MSELoss(),
        optimizer_ctor=lambda params, lr: make_optimizer(
            args.optimizer, params, lr,
            args.weight_decay, args.momentum,
            args.betas, args.eps, args.amsgrad,
        ),
        device=device,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


def build_common_server_kwargs(args, model_name, pred_len, dataset, clients):
    test_x, test_y = dataset["test"]
    return dict(
        model_name=model_name,
        seq_len=args.seq_len,
        pred_len=pred_len,
        clients=clients,
        test_data=(test_x, test_y),
        client_val_sets=dataset["client_val"],
        client_test_sets=dataset["client_test"],
        client_test_time=dataset.get("client_test_time", {}),
        result_dir=args.result_dir,
        save_dir=args.save_dir,
        lr=args.lr,
        eval_gap=args.eval_gap,
        warmup_rounds=args.warmup_rounds,
        slow_eval_gap=args.slow_eval_gap,
        restore_best=args.restore_best,
        early_stop_metric="rmse",
        patience=args.patience,
        min_delta=args.min_delta,
        region_id=dataset["region_label"],
        target=args.target,
        select_num_clients=args.select_num_clients,
        select_seed=args.select_seed,
        export_pred_clients=args.export_pred_clients,
        export_all_pred_clients=args.export_all_pred_clients,
        target_scaler=dataset.get("target_scaler"),
    )


def build_server(server_cls, algo, args, dataset, common_kwargs, device):
    if algo == "fedavg":
        return server_cls(**common_kwargs)

    if algo == "fedtrac":
        return server_cls(
            cluster_k=args.cluster_k,
            cluster_every=args.cluster_every,
            cluster_feature=args.cluster_feature,
            exit_delta_threshold=args.exit_delta_threshold,
            exit_patience=args.exit_patience,
            budget_M=args.budget_M,
            personal_param_prefixes=("head.",) if args.cluster_agg_mode == "partial" else (),
            export_client_metrics=args.export_client_metrics,
            **common_kwargs,
        )

    raise ValueError(f"Unknown algo: {algo}")


def main():
    args = parse_args()
    os.environ["URBANEV_ROOT"] = os.path.abspath(args.root_dir)

    run_dir = os.path.join(os.path.abspath(args.result_dir), RUN_ID)
    os.makedirs(run_dir, exist_ok=True)

    log_path = os.path.join(run_dir, "train.log")
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logger = setup_logger(log_path, level=log_level)

    device = pick_device(args.device)
    if args.device.startswith("cuda") and device == "cpu":
        logger.warning("CUDA requested but not available; falling back to CPU.")

    logger.info(f"Logging to: {log_path}")
    logger.info(f"[Paths] URBANEV_ROOT={os.environ['URBANEV_ROOT']}")
    logger.info(f"[Device] Using device: {device}")
    logger.info(f"[Data] data_days={args.data_days}, data_mode={args.data_mode}")

    seed_everything(args.seed)
    os.makedirs(args.result_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    pile_counts, station_detail = load_region_pile_info()
    pile_counts = {str(k): v for k, v in pile_counts.items()}

    for algo in args.algos:
        server_cls = ALGO2SERVER[algo]

        for pred_len in args.pred_lens:
            # Reset seed per pred_len so results are reproducible whether
            # running one pred_len at a time or all together.
            seed_everything(args.seed)

            datasets = prepare_federated_datasets(
                target=args.target,
                seq_len=args.seq_len,
                pred_len=pred_len,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                split_mode=args.split_mode,
                seed=args.seed,
                data_level=args.data_level,
                region_ids=args.region_ids,
                pile_counts=pile_counts,
                station_detail=station_detail,
                logger=logger,
                data_days=args.data_days,
                data_mode=args.data_mode,
                outlier_mode=args.outlier_mode,
                iqr_factor=args.iqr_factor,
            )

            if not datasets:
                logger.warning(
                    f"[Driver] no usable dataset for algo={algo}, pred_len={pred_len}"
                )
                continue

            for dataset in datasets:
                for model_name in args.models:
                    clients = build_clients(
                        server_cls, args, model_name, pred_len,
                        dataset["client_tr"], device,
                    )
                    common_kwargs = build_common_server_kwargs(
                        args, model_name, pred_len, dataset, clients,
                    )
                    server = build_server(
                        server_cls, algo, args, dataset, common_kwargs, device,
                    )

                    logger.info(
                        f"[Driver] start: algo={algo}, model={model_name}, "
                        f"region={dataset['region_label']}, pred_len={pred_len}, "
                        f"rounds={args.rounds}"
                    )
                    server.train(rounds=args.rounds)
                    logger.info(
                        f"[Driver] done: algo={algo}, model={model_name}, "
                        f"region={dataset['region_label']}, pred_len={pred_len}"
                    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("Fatal error in train.py")
        raise
