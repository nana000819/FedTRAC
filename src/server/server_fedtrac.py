import os
import math
import numpy as np
import torch

from server.server_base import ServerBase
from server.cluster_state import (
    ClusterState,
    update_best_snapshot,
    update_delta_ema,
    should_exit_cluster,
)
from client.client_fedtrac import build_clients as _build_clients
from flutils.updates import cpu_clone, fedavg_weighted
from flutils.metrics_io import append_csv, build_metric_row, merge_micro_stats
from flutils.cluster_features import (
    BEHAVIOR_CLUSTER_FEATURES,
    PARAM_VALUE_CLUSTER_FEATURES,
    build_behavior_feature_matrix,
    cluster_by_feature,
    l2_normalize,
    state_value_vector,
    uses_behavior_feature,
    uses_param_value_feature,
)


class FedTRACServer(ServerBase):
    """
    FedTRAC: federated learning with dynamic clustering.

    Three core modules (aligned with the paper):
      TRACC — Training-Response-Aware Client Clustering
      CWPFL — Cluster-wise Personalized Federated Learning
      TMCE  — Training-Maturity-Based Cluster Exit
    """

    def __init__(
        self,
        cluster_k=5,
        cluster_every=10,
        exit_delta_threshold=1e-4,
        exit_patience=3,
        budget_M=None,
        exit_mode="delta_ema",    # "rmse" | "delta_ema" | "both_and" | "both_or"
        min_improve=1e-4,
        rel_improve=0.002,
        delta_ema_beta=0.8,
        cluster_feature="delta_rmse",
        personal_param_prefixes=("head.",),
        export_client_metrics=False,
        **kwargs
    ):
        super().__init__(algo_name="fedtrac", **kwargs)

        self.cluster_k = int(cluster_k)
        self.cluster_every = int(cluster_every)
        self.exit_delta_threshold = float(exit_delta_threshold)
        self.exit_patience = int(exit_patience)
        self.budget_M = budget_M
        self.exit_mode = str(exit_mode)
        self.min_improve = float(min_improve)
        self.rel_improve = float(rel_improve) if rel_improve is not None else None
        self.delta_ema_beta = float(delta_ema_beta)
        self.cluster_feature = str(cluster_feature)
        if self.cluster_feature not in {
            "delta_rmse", "init_rmse", "adapt_rmse",
            *PARAM_VALUE_CLUSTER_FEATURES,
            *BEHAVIOR_CLUSTER_FEATURES,
        }:
            raise ValueError(
                "cluster_feature must be one of: "
                "'delta_rmse', 'init_rmse', 'adapt_rmse', "
                "'param_value', 'stat', 'pattern_cosine'"
            )

        self.personal_param_prefixes = tuple(personal_param_prefixes)
        self.export_client_metrics = bool(export_client_metrics)
        self.client_personal_state = {}
        self.round_idx = 0
        self.budget_spent = 0
        self.cluster_state = {}
        self.cluster_history = []
        self._cluster_version = 0
        self._static_recluster_logged = False

    # =========================================================
    # State utilities
    # =========================================================
    @staticmethod
    def _format_client_list(clients, limit=30):
        ids = [c.id for c in clients]
        return ids[:limit], ("" if len(ids) <= limit else f"...(+{len(ids) - limit})"), len(ids)

    def _log_cluster_members(self, tag=""):
        self.log(f"[FedTRAC] Cluster members {tag}:")
        for ck in sorted(self.cluster_state.keys()):
            show, suffix, size = self._format_client_list(self.cluster_state[ck].clients)
            self.log(f"  Cluster {ck} | size={size} | clients={show}{suffix}")

    def _is_personal_key(self, key: str) -> bool:
        return any(key.startswith(p) for p in self.personal_param_prefixes)

    # =========================================================
    # CWPFL: Cluster-wise Personalized Federated Learning — param helpers
    # =========================================================
    def _split_shared_and_personal(self, sd: dict):
        """Split a full state dict into (shared_params, personal_params)."""
        shared, personal = {}, {}
        for k, v in sd.items():
            vv = v.detach().cpu().clone()
            (personal if self._is_personal_key(k) else shared)[k] = vv
        return shared, personal

    def _compose_personalized_model(self, shared_sd: dict, personal_sd: dict | None = None):
        """Merge shared + personal weights on top of the current model template."""
        cur = cpu_clone(self.model.state_dict())
        cur.update(shared_sd)
        if personal_sd:
            cur.update(personal_sd)
        return cur

    # =========================================================
    # Evaluation utilities
    # =========================================================
    def _rmse_on_val(self, model, cid) -> float:
        ds = self.client_val_sets.get(cid)
        if not ds:
            return float("nan")
        Xv, yv = ds
        if Xv is None or yv is None or np.asarray(yv).size == 0:
            return float("nan")
        return float(self.evaluator.test_metrics(model, (Xv, yv)).get("RMSE", float("nan")))

    def _cluster_micro_metrics_personalized(self, shared_sd, cluster_clients, split="val"):
        """Eval each client with its restored personal head; return (micro_stats, n_total)."""
        sets = self.client_test_sets if split == "test" else self.client_val_sets
        parts = []
        for c in cluster_clients:
            ds = sets.get(c.id)
            if ds is None:
                continue
            full_sd = self._compose_personalized_model(shared_sd, self.client_personal_state.get(c.id, {}))
            self.model.load_state_dict(full_sd, strict=True)
            self.model = self.model.to(self.device)
            parts.append((self.evaluator.test_metrics(self.model, ds), int(np.asarray(ds[1]).size)))
        return merge_micro_stats(parts), int(sum(n for _, n in parts))

    def _eval_routed_all_on_val(self):
        """Evaluate every cluster on val; active clusters use current state, exited use best."""
        parts = []
        for cs in self.cluster_state.values():
            if not cs.clients:
                continue
            shared_sd = cs.shared_state if cs.active else cs.best_shared_state
            stats_k, n_k = self._cluster_micro_metrics_personalized(shared_sd, cs.clients, split="val")
            if stats_k and int(n_k) > 0:
                parts.append((stats_k, int(n_k)))
        return merge_micro_stats(parts), int(sum(n for _, n in parts))

    # =========================================================
    # TRACC: Training-Response-Aware Client Clustering
    # =========================================================
    def _probe_client(self, client, before_shared_sd):
        """One budgeted probe: load weights → eval → train one round → eval → export."""
        client.load_partial_state(before_shared_sd, self.client_personal_state.get(client.id, {}))
        rb = self._rmse_on_val(client.model, client.id)
        client.train_one_round()
        self.budget_spent += 1
        ra = self._rmse_on_val(client.model, client.id)
        d = float(rb - ra) if (rb == rb and ra == ra) else float("nan")
        after_shared_sd, after_personal_sd = client.export_partial_state(self.personal_param_prefixes)
        self.client_personal_state[client.id] = cpu_clone(after_personal_sd)
        return rb, ra, d, after_shared_sd

    def _cluster_by_behavior(self, clients, base_sd_map):
        """Cluster using static data-derived features (no probe step needed)."""
        if not clients:
            return None, None, None
        feature_matrix = build_behavior_feature_matrix(clients, self.cluster_feature)
        k = min(self.cluster_k, len(clients))
        clusters = cluster_by_feature(clients, feature_matrix, k)
        globals_ = {
            ck: fedavg_weighted([base_sd_map[c.id] for c in clist],
                                [int(getattr(c, "num_samples", 1)) for c in clist])
            for ck, clist in clusters.items()
        }
        return clusters, globals_, {}

    def _cluster_by_training_response(self, active_clients, base_sd_map):
        """Probe clients and cluster by their training-response features (core TRACC)."""
        use_param_value = uses_param_value_feature(self.cluster_feature)

        after_shared_map, after_w_map, deltas, features, clients_used = {}, {}, [], [], []
        for c in active_clients:
            if self.budget_spent >= self.budget_M:
                break
            rb, ra, d, after_shared_sd = self._probe_client(c, base_sd_map[c.id])
            clients_used.append(c)
            deltas.append(d)
            if use_param_value:
                after_full_sd = self._compose_personalized_model(
                    after_shared_sd, self.client_personal_state.get(c.id, {}))
                feat = state_value_vector(after_full_sd)
            elif self.cluster_feature == "init_rmse":
                feat = rb
            elif self.cluster_feature == "adapt_rmse":
                feat = ra
            else:
                feat = d  # delta_rmse (default)
            features.append(feat)
            after_shared_map[c.id] = after_shared_sd
            after_w_map[c.id] = int(getattr(c, "num_samples", 1))

        if not clients_used:
            return None, None, None

        k = min(self.cluster_k, len(clients_used))
        if use_param_value:
            features = l2_normalize(np.vstack(features))
        clusters = cluster_by_feature(clients_used, features, k)
        globals_ = {
            ck: fedavg_weighted([after_shared_map[c.id] for c in clist], [after_w_map[c.id] for c in clist])
            for ck, clist in clusters.items()
        }
        return clusters, globals_, {c.id: d for c, d in zip(clients_used, deltas)}

    def _build_clusters(self, active_clients, base_sd_map):
        """Route to behavior-feature or training-response clustering."""
        if uses_behavior_feature(self.cluster_feature):
            return self._cluster_by_behavior(active_clients, base_sd_map)
        return self._cluster_by_training_response(active_clients, base_sd_map)

    def _maybe_recluster_active_clients(self, init_rmse_avg):
        """Periodically re-run TRACC on all still-active clients."""
        if self.cluster_every <= 0 or (self.round_idx % self.cluster_every) != 0:
            return
        if uses_behavior_feature(self.cluster_feature):
            if not self._static_recluster_logged:
                self.log(f"[FedTRAC] Skip recluster: cluster_feature={self.cluster_feature} "
                         "is a static data-derived feature.")
                self._static_recluster_logged = True
            return

        active_clients, base_sd_map = [], {}
        for cs in self.cluster_state.values():
            if not cs.active:
                continue
            for c in cs.clients:
                active_clients.append(c)
                base_sd_map[c.id] = cs.shared_state

        budget_remaining = self.budget_M - self.budget_spent
        if len(active_clients) < 2 or self.budget_spent >= self.budget_M:
            return
        if budget_remaining < len(active_clients):
            self.log(f"[FedTRAC] Skip recluster at round={self.round_idx}: "
                     f"need {len(active_clients)} budget, only {budget_remaining} left.")
            return

        self._cluster_version += 1
        clusters2, globals2, _ = self._build_clusters(active_clients, base_sd_map)
        if clusters2 is None:
            return
        self.cluster_state = self._make_cluster_states(clusters2, globals2)
        self.log(f"[FedTRAC] Reclustered at round={self.round_idx}. "
                 f"num_clusters={len(self.cluster_state)}, budget_spent={self.budget_spent}")
        self._log_cluster_members(tag=f"recluster_r{self.round_idx}")

    # =========================================================
    # Cluster state management
    # =========================================================
    def _make_cluster_states(self, clusters, cluster_shared_globals) -> dict:
        result = {}
        for ck, clist in clusters.items():
            sd0 = cpu_clone(cluster_shared_globals[ck])
            result[ck] = ClusterState(clients=clist, shared_state=sd0,
                                      best_shared_state=cpu_clone(sd0))
        return result

    def snapshot_cluster(self, ck, cs: ClusterState, init_rmse_avg=None, tag=None):
        init_rmse_avg = init_rmse_avg or {}
        tag = tag or f"v{self._cluster_version}_r{self.round_idx}"
        self.cluster_history.append(dict(
            tag=f"{tag}_c{ck}", cluster_id=ck,
            clients=cs.clients, client_ids=[c.id for c in cs.clients],
            best_shared_state=cpu_clone(cs.best_shared_state),
            best_rmse=cs.best_rmse, rounds_trained=cs.rounds_trained,
            budget_spent=cs.budget_spent,
            init_rmse_avg=float(init_rmse_avg.get(ck, float("nan"))),
        ))

    # =========================================================
    # CWPFL: Cluster-wise Personalized Federated Learning
    # =========================================================
    def _run_cwpfl_round(self, ck, cs: ClusterState):
        """Probe all cluster clients, aggregate shared params (CWPFL)."""
        cost_k = len(cs.clients)
        if cost_k == 0 or (self.budget_spent + cost_k) > self.budget_M:
            return None

        deltas, shared_sds, ws = [], [], []
        for c in cs.clients:
            _, _, d, after_shared_sd = self._probe_client(c, cs.shared_state)
            deltas.append(d)
            shared_sds.append(after_shared_sd)
            ws.append(int(getattr(c, "num_samples", 1)))

        cs.shared_state = cpu_clone(fedavg_weighted(shared_sds, ws))
        cs.rounds_trained += 1
        cs.budget_spent += cost_k

        stats, _ = self._cluster_micro_metrics_personalized(cs.shared_state, cs.clients, split="val")
        rmse_k = float(stats.get("RMSE", float("nan"))) if stats else float("nan")
        median_delta = float(np.nanmedian(np.asarray(deltas, dtype=np.float64))) if deltas else float("nan")
        return rmse_k, median_delta

    # =========================================================
    # CSV writers
    # =========================================================
    def _append_cluster_results(self, rows):
        header = ["cluster_id", "client_ids", "cluster_size", "n_test", "RMSE", "MAE", "MSE",
                  "init_rmse_avg", "best_rmse", "rounds_trained", "budget_spent"]
        for row in rows:
            append_csv(self.result_dir, row, name="cluster_results.csv",
                       header_order=header, float_format="%.6f")

    def _append_client_metric_results(self, cluster_tag, shared_state, clients):
        if not self.export_client_metrics:
            return
        header = ["cluster_id", "client_id", "n_test", "RMSE", "MAE", "MSE", "MAPE", "RAE"]
        for c in clients:
            ds = self.client_test_sets.get(str(c.id))
            if ds is None:
                continue
            full_sd = self._compose_personalized_model(shared_state, self.client_personal_state.get(c.id, {}))
            self.model.load_state_dict(full_sd, strict=True)
            self.model = self.model.to(self.device)
            st = self.evaluator.test_metrics(self.model, ds)
            append_csv(self.result_dir,
                       dict(cluster_id=cluster_tag, client_id=str(c.id),
                            n_test=int(np.asarray(ds[1]).size),
                            RMSE=float(st.get("RMSE", float("nan"))),
                            MAE=float(st.get("MAE",  float("nan"))),
                            MSE=float(st.get("MSE",  float("nan"))),
                            MAPE=float(st.get("MAPE", float("nan"))),
                            RAE=float(st.get("RAE",  float("nan")))),
                       name="client_results.csv", header_order=header, float_format="%.6f")

    # =========================================================
    # Final evaluation
    # =========================================================
    def _collect_test_metrics(self, evaluated):
        """Run test evaluation per cluster; return (cluster_rows, all_parts, used_clients, pred_rows)."""
        cluster_rows, all_parts, used_clients, pred_rows = [], [], set(), []
        target_export_ids = set(self.get_export_client_ids())

        for item in evaluated:
            uniq = [c for c in item["clients"] if c.id not in used_clients]
            if not uniq:
                continue
            for c in uniq:
                used_clients.add(c.id)

            stats_t, n_test = self._cluster_micro_metrics_personalized(
                item["best_shared_state"], uniq, split="test")
            if not stats_t or n_test <= 0:
                continue

            cluster_rows.append(dict(
                cluster_id=item["tag"],
                client_ids="|".join(map(str, [c.id for c in uniq])),
                cluster_size=len(uniq), n_test=int(n_test),
                RMSE=float(stats_t.get("RMSE", float("nan"))),
                MAE=float(stats_t.get("MAE",  float("nan"))),
                MSE=float(stats_t.get("MSE",  float("nan"))),
                init_rmse_avg=float(item.get("init_rmse_avg", float("nan"))),
                best_rmse=float(item.get("best_rmse", float("nan"))),
                rounds_trained=int(item.get("rounds_trained", 0)),
                budget_spent=int(item.get("budget_spent", 0)),
            ))
            all_parts.append((stats_t, int(n_test)))
            self._append_client_metric_results(item["tag"], item["best_shared_state"], uniq)

            if target_export_ids and self.client_test_time:
                for c in uniq:
                    cid = str(c.id)
                    if (cid not in target_export_ids or cid not in self.client_test_sets
                            or cid not in self.client_test_time):
                        continue
                    full_sd = self._compose_personalized_model(
                        item["best_shared_state"], self.client_personal_state.get(c.id, {}))
                    self.model.load_state_dict(full_sd, strict=True)
                    self.model = self.model.to(self.device)
                    pred_rows.extend(self.evaluator.collect_predictions(
                        self.model,
                        client_sets={cid: self.client_test_sets[cid]},
                        client_time_map={cid: self.client_test_time[cid]},
                        client_ids=[cid], device=self.device,
                        region_id=self.region_id, target=self.target,
                        pred_len=self.pred_len, model_name=self.model_name,
                        algorithm=self.algo_name,
                    ))
        return cluster_rows, all_parts, used_clients, pred_rows

    def _write_evaluation_outputs(self, cluster_rows, all_parts, pred_rows, n_clients_covered):
        stats_all = merge_micro_stats(all_parts)
        if stats_all is not None:
            self.evaluator.append_csv(
                build_metric_row(
                    region_id=self.region_id, target=self.target, pred_len=self.pred_len,
                    model_name=self.model_name, algorithm=f"{self.algo_name}_all_micro",
                    stats=stats_all,
                ),
                self.result_dir,
            )
            self.log(f"[FedTRAC] Appended ROUTED ALL micro to evaluation_results.csv | "
                     f"clusters_used={len(all_parts)} | clients_covered={n_clients_covered}")
            cluster_rows.append(dict(
                cluster_id="ALL", client_ids="",
                cluster_size=int(n_clients_covered),
                n_test=int(sum(n for _, n in all_parts)),
                RMSE=float(stats_all.get("RMSE", float("nan"))),
                MAE=float(stats_all.get("MAE",  float("nan"))),
                MSE=float(stats_all.get("MSE",  float("nan"))),
                init_rmse_avg=float("nan"), best_rmse=float("nan"),
                rounds_trained=int(self.round_idx), budget_spent=int(self.budget_spent),
            ))
        else:
            self.log("[FedTRAC] ROUTED ALL micro skipped (no valid cluster parts).")

        if cluster_rows:
            self._append_cluster_results(cluster_rows)
            self.log("[FedTRAC] Appended per-cluster + ALL test metrics to cluster_results.csv")
        if self.export_client_metrics:
            self.log("[FedTRAC] Appended per-client test metrics to client_results.csv")
        if pred_rows:
            self.evaluator.append_prediction_rows(pred_rows, self.result_dir)
            self.log(f"[FedTRAC] Appended prediction traces to: "
                     f"{os.path.join(self.result_dir, 'prediction_traces.csv')}")

        model_path = os.path.join(
            self.save_dir,
            f"{self.algo_name}_{self.model_name}_{self.target}"
            f"_region{self.region_id}_predlen{self.pred_len}.pt"
        )
        torch.save(self.model.state_dict(), model_path)
        self.log(f"[FedTRAC] Saved model to: {model_path}")

    def _evaluate_final(self, init_rmse_avg):
        """Snapshot active clusters, test-evaluate all, write outputs."""
        for ck, cs in self.cluster_state.items():
            if cs.active and cs.clients:
                self.snapshot_cluster(ck, cs, init_rmse_avg=init_rmse_avg,
                                      tag=f"final_r{self.round_idx}")
        seen, evaluated = set(), []
        for item in self.cluster_history:
            if item["tag"] not in seen:
                seen.add(item["tag"])
                evaluated.append(item)
        if not self.client_test_sets:
            return
        cluster_rows, all_parts, used_clients, pred_rows = self._collect_test_metrics(evaluated)
        self._write_evaluation_outputs(cluster_rows, all_parts, pred_rows, len(used_clients))

    # =========================================================
    # Training orchestration helpers
    # =========================================================
    def _prepare_training(self, rounds):
        if not self.clients:
            raise RuntimeError("No clients constructed. Check data split/region_id.")
        if self.budget_M is None:
            self.budget_M = len(self.clients) * int(rounds if rounds is not None else 100)
        self.log(
            f"[FedTRAC] cluster_k={self.cluster_k}, cluster_every={self.cluster_every}, "
            f"cluster_feature={self.cluster_feature}, exit_mode={self.exit_mode}, "
            f"rel_improve={self.rel_improve}, min_improve={self.min_improve}, "
            f"delta_ema_beta={self.delta_ema_beta}, "
            f"exit_delta_threshold={self.exit_delta_threshold}, "
            f"exit_patience={self.exit_patience}, budget_M={self.budget_M}"
        )

    def _initialize_personalized_states(self):
        """Set each client to the global init weights; return the shared part."""
        init_full = cpu_clone(self.model.state_dict())
        init_shared, init_personal = self._split_shared_and_personal(init_full)
        self.client_personal_state = {c.id: cpu_clone(init_personal) for c in self.clients}
        self.model.load_state_dict(init_full, strict=True)
        self.model = self.model.to(self.device)
        return init_shared

    def _evaluate_initial_client_rmse(self, init_shared_state) -> dict:
        """Compute per-client validation RMSE before any training."""
        rmse_map = {}
        for c in self.clients:
            full_sd = self._compose_personalized_model(
                init_shared_state, self.client_personal_state.get(c.id, {}))
            self.model.load_state_dict(full_sd, strict=True)
            self.model = self.model.to(self.device)
            rmse_map[c.id] = self._rmse_on_val(self.model, c.id)
        return rmse_map

    def _initialize_clusters(self, clients, base_shared_state, init_rmse_map):
        """Run TRACC initial probe; set self.cluster_state; return init_rmse_avg or None."""
        base_sd_map = {c.id: base_shared_state for c in clients}
        clusters, globals_, _ = self._build_clusters(clients, base_sd_map)
        if clusters is None:
            self.log("[FedTRAC] Budget exhausted during initial probe; stop.")
            return None

        init_rmse_avg = {
            ck: float(np.mean([v for v in (init_rmse_map.get(c.id, float("nan")) for c in clist)
                                if not math.isnan(v)]) or float("nan"))
            for ck, clist in clusters.items()
        }
        self.cluster_state = self._make_cluster_states(clusters, globals_)
        self.log(f"[FedTRAC] Initial clustering done. "
                 f"num_clusters={len(self.cluster_state)}, budget_spent={self.budget_spent}")
        self._log_cluster_members(tag="init")
        for ck, cs in self.cluster_state.items():
            self.log(f"[FedTRAC] Cluster {ck}: size={len(cs.clients)}, "
                     f"init_rmse_avg={init_rmse_avg.get(ck, float('nan')):.4f}")
        return init_rmse_avg

    def _run_one_global_round(self, init_rmse_avg, prog_header):
        """One round of CWPFL + TMCE across all active clusters; return True if any ran."""
        progressed = False
        for ck in sorted(self.cluster_state.keys()):
            cs = self.cluster_state[ck]
            if not cs.active:
                continue
            out = self._run_cwpfl_round(ck, cs)
            if out is None:
                continue

            rmse_k, median_delta = out
            update_best_snapshot(cs, rmse_k,
                                 rel_improve=self.rel_improve,
                                 min_improve=self.min_improve)
            update_delta_ema(cs, median_delta,
                             beta=self.delta_ema_beta,
                             threshold=self.exit_delta_threshold)

            if should_exit_cluster(cs, patience=self.exit_patience,
                                   exit_mode=self.exit_mode):
                cs.active = False
                show, suffix, size = self._format_client_list(cs.clients)
                self.log(
                    f"[Cluster {ck}] EXIT at round={self.round_idx} | mode={self.exit_mode} | "
                    f"val_rmse={rmse_k:.6f}, best_rmse={cs.best_rmse:.6f}, "
                    f"no_improve={cs.no_improve_streak} | "
                    f"delta={median_delta:.6f}, delta_ema={cs.delta_ema:.6f}, "
                    f"streak={cs.exit_streak} | size={size} | clients={show}{suffix}"
                )
                self.snapshot_cluster(ck, cs, init_rmse_avg=init_rmse_avg,
                                      tag=f"exit_r{self.round_idx}")

            budget_remaining = self.budget_M - self.budget_spent
            self.log(
                f"[Cluster {ck} | Round {cs.rounds_trained}] "
                f"val_rmse={rmse_k:.6f}, best_rmse={cs.best_rmse:.6f}, "
                f"no_improve={cs.no_improve_streak}, "
                f"delta={median_delta:.6f}, delta_ema={cs.delta_ema:.6f}, "
                f"streak={cs.exit_streak}, mode={self.exit_mode}, "
                f"budget_remaining={budget_remaining}"
            )
            append_csv(
                self.result_dir,
                dict(round=self.round_idx, cluster_id=ck, cluster_size=len(cs.clients),
                     median_delta_rmse=float(median_delta), delta_ema=float(cs.delta_ema),
                     val_RMSE=float(rmse_k), best_rmse=float(cs.best_rmse),
                     exit_streak=int(cs.exit_streak),
                     no_improve_streak=int(cs.no_improve_streak),
                     active=int(cs.active), budget_spent=int(self.budget_spent),
                     budget_remaining=int(budget_remaining)),
                name="cluster_progress.csv", header_order=prog_header, float_format="%.6f"
            )
            progressed = True
        return progressed

    def _record_round_validation_metrics(self):
        round_num = int(self.round_idx + 1)
        stats_all, _ = self._eval_routed_all_on_val()
        if not stats_all:
            return
        rmse_all = float(stats_all.get("RMSE", float("nan")))
        mae_all  = float(stats_all.get("MAE",  float("nan")))
        self.log(f"[Eval:val] Round{round_num}: RMSE={rmse_all:.4f}, MAE={mae_all:.4f}")
        self.val_rmse.append(rmse_all)
        self.val_mae.append(mae_all)
        self.val_loss.append(float("nan"))
        self.recorded_eval_rounds.append(round_num)
        if not np.isnan(rmse_all) and rmse_all < self.best_metric - self.min_delta:
            self.best_metric = rmse_all
            self.no_improve = 0
        elif not np.isnan(rmse_all):
            self.no_improve += 1
        append_csv(self.result_dir, {"round": round_num, "RMSE": rmse_all},
                   name="round_metrics.csv", header_order=["round", "RMSE"],
                   float_format="%.6f")

    def _run_clusterwise_training(self, init_rmse_avg, prog_header):
        """Main CWPFL + TMCE loop until budget exhausted or all clusters exit."""
        while (self.budget_spent < self.budget_M) and any(
                cs.active for cs in self.cluster_state.values()):
            progressed = self._run_one_global_round(init_rmse_avg, prog_header)
            if progressed:
                self._record_round_validation_metrics()
            self.round_idx += 1
            self._maybe_recluster_active_clients(init_rmse_avg)
            if not progressed:
                break

    # =========================================================
    # Main entry point
    # =========================================================
    def train(self, rounds):
        self._prepare_training(rounds)

        init_shared_state = self._initialize_personalized_states()
        init_rmse_map     = self._evaluate_initial_client_rmse(init_shared_state)
        init_rmse_avg     = self._initialize_clusters(
            clients=self.clients,
            base_shared_state=init_shared_state,
            init_rmse_map=init_rmse_map,
        )
        if init_rmse_avg is None:
            return

        prog_header = ["round", "cluster_id", "cluster_size",
                       "median_delta_rmse", "delta_ema", "val_RMSE", "best_rmse",
                       "exit_streak", "no_improve_streak",
                       "active", "budget_spent", "budget_remaining"]
        append_csv(self.result_dir, {h: h for h in prog_header},
                   name="cluster_progress.csv", header_order=prog_header, float_format="%s")

        self._run_clusterwise_training(init_rmse_avg, prog_header)
        self._evaluate_final(init_rmse_avg)

    # The actual implementation lives in client/client_fedtrac.py.
    build_clients = staticmethod(_build_clients)
