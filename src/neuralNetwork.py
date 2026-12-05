import torch
from torch import nn

class NeuralNetwork(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        n_classes: int,
        hidden_layer: tuple[int, ...] = (128, 64),
        activation_layer: tuple[str, ...] = ("relu", "relu"),
        dropout: float | tuple[float, ...] = 0.3,
        use_batchnorm: bool = True,
        pad_idx: int = 0
    ):
        super().__init__()

        if len(hidden_layer) != len(activation_layer):
            raise ValueError("hidden_layer and activation_layer must have the same length.")

        # Allow passing either a single float (e.g. 0.3) or a tuple per layer (e.g. (0.3, 0.2))
        if isinstance(dropout, (int, float)):
            dropouts = (float(dropout),) * len(hidden_layer)
        else:
            if len(dropout) != len(hidden_layer):
                raise ValueError("dropout tuple must match hidden_layer length.")
            dropouts = dropout

        activations = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
            "leaky_relu": nn.LeakyReLU,
            "gelu": nn.GELU
        }

        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_dropout = nn.Dropout(dropouts[0] if dropouts else 0.0)

        # Build explicit layer blocks without nn.Sequential
        self.linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        in_features = embed_dim
        for out_features, act_name, drop_p in zip(hidden_layer, activation_layer, dropouts):
            act_key = act_name.lower()
            if act_key not in activations:
                raise ValueError(f"Unsupported activation: {act_name}")

            self.linears.append(nn.Linear(in_features, out_features))
            self.norms.append(nn.BatchNorm1d(out_features) if use_batchnorm else nn.Identity())
            self.acts.append(activations[act_key]())
            self.dropouts.append(nn.Dropout(drop_p))

            in_features = out_features

        self.output_layer = nn.Linear(in_features, n_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # 1. Lookup embeddings: (batch_size, seq_len) -> (batch_size, seq_len, embed_dim)
        embedded = self.embedding(input_ids)

        # 2. Masked Global Average Pooling (ignores <PAD> tokens)
        mask = (input_ids != self.pad_idx).unsqueeze(-1).float()
        summed = (embedded * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        x = summed / lengths

        x = self.embed_dropout(x)

        # 3. Hidden blocks: Linear -> BatchNorm -> Activation -> Dropout
        for linear, norm, act, drop in zip(self.linears, self.norms, self.acts, self.dropouts):
            x = linear(x)
            x = norm(x)
            x = act(x)
            x = drop(x)

        # 4. Raw logits (CrossEntropyLoss applies Softmax internally)
        logits = self.output_layer(x)
        return logits