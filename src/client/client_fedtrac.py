from .client_base import ClientBase

__all__ = ["ClientFedTRAC", "build_clients"]


class ClientFedTRAC(ClientBase):
    """Client used by FedTRACServer. Supports partial state load/export for personalized heads."""

    def load_partial_state(self, shared_sd, personal_sd=None):
        """Load shared weights and optionally restore personal head weights."""
        cur = self.model.state_dict()
        cur.update(shared_sd)
        if personal_sd is not None:
            cur.update(personal_sd)
        self.model.load_state_dict(cur, strict=True)

    def export_partial_state(self, personal_prefixes=("head.",)):
        """Split state dict into shared and personal parts by key prefix."""
        sd = self.model.state_dict()
        shared_sd, personal_sd = {}, {}
        for k, v in sd.items():
            target = personal_sd if any(k.startswith(p) for p in personal_prefixes) else shared_sd
            target[k] = v.detach().cpu().clone()
        return shared_sd, personal_sd

    def train_one_round(self):
        self.model.train()
        opt = self.optimizer_ctor(self.model.parameters(), lr=self.lr)
        loader = self.load_trainloader()

        for _ in range(self.local_epochs):
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad()
                pred = self.model(xb, "None")
                assert pred.shape == yb.shape, (
                    f"Shape mismatch: pred={pred.shape}, yb={yb.shape}"
                )
                loss = self.loss_fn(pred, yb)
                loss.backward()
                opt.step()


def build_clients(client_data_dict, model_ctor, loss_fn, optimizer_ctor,
                  device, local_epochs, batch_size, lr, **kwargs):
    """Factory: create one ClientFedTRAC per entry in client_data_dict."""
    return [
        ClientFedTRAC(
            cid=str(cid), model_ctor=model_ctor, loss_fn=loss_fn,
            optimizer_ctor=lambda params, lr=lr: optimizer_ctor(params, lr),
            X=X, y=y, device=device,
            local_epochs=local_epochs, batch_size=batch_size, lr=lr,
        )
        for cid, (X, y) in client_data_dict.items()
    ]
