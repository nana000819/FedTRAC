from dataclasses import dataclass
from flutils.updates import cpu_clone


@dataclass
class ClusterState:
    """Mutable state for one federated cluster (CWPFL + TMCE)."""
    clients: list
    shared_state: dict
    best_shared_state: dict
    best_rmse: float = float("inf")
    rounds_trained: int = 0
    budget_spent: int = 0
    active: bool = True
    exit_streak: int = 0
    no_improve_streak: int = 0
    delta_ema: float = float("nan")
    saved: bool = False


# ---- TMCE: Training-Maturity-Based Cluster Exit ----

def update_best_snapshot(cs: ClusterState, rmse_k: float, *,
                         rel_improve, min_improve) -> None:
    """Track best shared state; update no-improve streak (RMSE arm of TMCE)."""
    if rmse_k != rmse_k:  # NaN
        return
    thr = (rel_improve * (cs.best_rmse + 1e-12)
           if cs.best_rmse != float("inf") and rel_improve is not None
           else min_improve)
    if cs.best_rmse == float("inf") or rmse_k < cs.best_rmse - thr:
        cs.best_rmse = rmse_k
        cs.best_shared_state = cpu_clone(cs.shared_state)
        cs.no_improve_streak = 0
    else:
        cs.no_improve_streak += 1


def update_delta_ema(cs: ClusterState, median_delta: float, *,
                     beta: float, threshold: float) -> None:
    """Update delta EMA and exit streak (delta arm of TMCE)."""
    if median_delta == median_delta:  # not NaN
        cs.delta_ema = (median_delta if cs.delta_ema != cs.delta_ema
                        else beta * cs.delta_ema + (1 - beta) * median_delta)
    cs.exit_streak = (
        cs.exit_streak + 1
        if cs.delta_ema == cs.delta_ema and cs.delta_ema < threshold
        else 0
    )


def should_exit_cluster(cs: ClusterState, *,
                        patience: int, exit_mode: str) -> bool:
    """Return True if TMCE exit conditions are satisfied."""
    exit_by_rmse  = cs.no_improve_streak >= patience
    exit_by_delta = cs.exit_streak >= patience
    if exit_mode == "rmse":      return exit_by_rmse
    if exit_mode == "delta_ema": return exit_by_delta
    if exit_mode == "both_and":  return exit_by_rmse and exit_by_delta
    return exit_by_rmse or exit_by_delta  # both_or
