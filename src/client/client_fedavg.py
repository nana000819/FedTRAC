from .client_base import ClientBase

__all__ = ["ClientAVG"]


class ClientAVG(ClientBase):

    def train(self):
        self.model.train()
        opt = self.optimizer_ctor(self.model.parameters(), lr=self.lr)
        loader = self.load_trainloader()

        for _ in range(self.local_epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                pred = self.model(xb, "None")
                assert pred.shape == yb.shape, (
                    f"[ClientAVG] shape mismatch: pred={pred.shape}, yb={yb.shape}"
                )
                loss = self.loss_fn(pred, yb)
                loss.backward()
                opt.step()

    def train_one_round(self):
        return self.train()
