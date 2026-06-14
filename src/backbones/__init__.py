from .models import Fcnn, Lstm, Gcn, Gcnlstm, Astgcn

SUPPORTED_MODELS = ["fcnn", "lstm", "gcn", "gcnlstm", "astgcn"]


def get_model(model_name, seq_len, pred_len, adj_dense=None, **kwargs):
    name = model_name.lower()
    if name in {"gcn", "gcnlstm", "astgcn"} and adj_dense is None:
        adj_dense = torch.eye(1)

    if name == "fcnn":
        hidden_dim = kwargs.get("hidden_dim", 128)
        proj_dim = kwargs.get("proj_dim", 64)
        return Fcnn(n_fea=1, pred_len=pred_len, node=1, seq=seq_len,
                    hidden_dim=hidden_dim, proj_dim=proj_dim)

    elif name == "lstm":
        lstm_hidden_dim = kwargs.get("lstm_hidden_dim", 16)
        proj_dim = kwargs.get("proj_dim", 64)
        return Lstm(seq=seq_len, n_fea=1, pred_len=pred_len, node=1,
                    lstm_hidden_dim=lstm_hidden_dim, proj_dim=proj_dim)

    elif name == "gcn":
        return Gcn(seq=seq_len, n_fea=1, adj_dense=adj_dense)
    elif name == "gcnlstm":
        return Gcnlstm(seq=seq_len, n_fea=1, adj_dense=adj_dense)
    elif name == "astgcn":
        return Astgcn(adj_dense=adj_dense, nb_block=2, in_channels=1, K=3,
                      nb_chev_filter=64, nb_time_filter=64, time_strides=1,
                      num_for_predict=pred_len, len_input=seq_len, num_of_vertices=1)
    else:
        raise ValueError(f"Unknown model: {model_name}")



