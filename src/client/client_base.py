import torch
from torch.utils.data import DataLoader, TensorDataset


class ClientBase:
    """Base FL client. Each client holds its own local dataset and model."""

    def __init__(self, cid, model_ctor, loss_fn, optimizer_ctor,
                 X, y, lr, device="cpu", local_epochs=1,
                 batch_size=64, logger=None, target_scaler=None):
        self.id = cid
        self.model_ctor = model_ctor
        self.loss_fn = loss_fn
        self.optimizer_ctor = optimizer_ctor
        self.device = device
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.logger = logger
        self.target_scaler = target_scaler

        # Keep tensors on CPU; move to device only during training
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

        self.model = self.model_ctor().to(self.device)
        # Single-client = single node; prevents dimension mismatches inside models
        if hasattr(self.model, "nodes"):
            try:
                self.model.nodes = 1
            except Exception:
                pass

    def log(self, msg: str):
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)

    @property
    def num_samples(self):
        return len(self.y)

    def load_trainloader(self):
        X = self.X.unsqueeze(1)   # [B, 1, seq]
        dataset = TensorDataset(X, self.y)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

    def set_global_weights(self, state_dict):
        self.model.load_state_dict(state_dict, strict=True)
        self.model = self.model.to(self.device)

    def train(self):
        raise NotImplementedError
