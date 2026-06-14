import copy
import torch

def sd_average(state_dicts, weights):
    out = copy.deepcopy(state_dicts[0])
    for k in out: out[k] = out[k] * weights[0]
    for i in range(1, len(state_dicts)):
        for k in out: out[k] += state_dicts[i][k] * weights[i]
    return out

def flatten_grads(model: torch.nn.Module) -> torch.Tensor:
    parts = []
    for p in model.parameters():
        g = p.grad
        parts.append((torch.zeros_like(p) if g is None else g.detach()).flatten())
    return torch.cat(parts) if parts else torch.tensor([], dtype=torch.float32)

def apply_flat_update(model: torch.nn.Module, flat_grad: torch.Tensor, lr: float):
    """Equivalent to param.data -= lr * grad."""
    ptr = 0
    for p in model.parameters():
        n = p.numel()
        upd = flat_grad[ptr:ptr+n].view_as(p)
        p.data -= lr * upd
        ptr += n


def cpu_clone(sd: dict) -> dict:
    """Return a detached CPU copy of a state dict."""
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def fedavg_weighted(sds: list, ws: list) -> dict:
    """Weighted FedAvg of state dicts (weights need not sum to 1)."""
    s = float(sum(ws)) + 1e-12
    return sd_average(sds, [w / s for w in ws])
