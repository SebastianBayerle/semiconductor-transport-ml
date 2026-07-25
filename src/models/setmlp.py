import torch
import torch.nn as nn


class DeepSetsRegressor(nn.Module):
    """
    Deep Sets regressor.

    Parameters
    ----------
    point_dim : int
        Dimension of each point (for you: 2 -> [L11, temperature])

    output_dim : int
        Number of regression targets.

    point_hidden_dims : sequence[int]
        Hidden dimensions of the shared point encoder φ.

    reg_hidden_dims : sequence[int]
        Hidden dimensions of the regression head ρ.

    activation : str
        relu | gelu | tanh

    dropout : float

    pooling : str
        mean | max | mean_max
    """

    def __init__(
        self,
        output_dim: int,
        point_dim: int = 2,
        point_hidden_dims=(128, 128, 128),
        reg_hidden_dims=(256, 128),
        activation="relu",
        dropout: float = 0.1,
        pooling: str = "mean_max",
    ):
        super().__init__()

        if pooling not in {"mean", "max", "mean_max"}:
            raise ValueError(
                f"Unknown pooling={pooling!r}. "
                "Choose from 'mean', 'max', or 'mean_max'."
            )

        self.pooling = pooling
        self.point_hidden_dims = list(point_hidden_dims)
        self.reg_hidden_dims = list(reg_hidden_dims)

        if activation == "relu":
            activation_layer = nn.ReLU
        elif activation == "gelu":
            activation_layer = nn.GELU
        elif activation == "tanh":
            activation_layer = nn.Tanh
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # --------------------------------------------------
        # Point encoder φ
        # --------------------------------------------------

        point_layers = []
        prev_dim = point_dim
        
        for i, hidden_dim in enumerate(self.point_hidden_dims):
            point_layers.append(nn.Linear(prev_dim, hidden_dim))
        
            is_last_layer = i == len(self.point_hidden_dims) - 1
            
            if not is_last_layer:
                point_layers.append(activation_layer())
        
                if dropout > 0:
                    point_layers.append(nn.Dropout(dropout))
        
            prev_dim = hidden_dim
        
        self.point_encoder = nn.Sequential(*point_layers)

        encoder_output_dim = prev_dim

        # --------------------------------------------------
        # Pooling
        # --------------------------------------------------

        pooled_dim = (
            2 * encoder_output_dim
            if pooling == "mean_max"
            else encoder_output_dim
        )

        # --------------------------------------------------
        # Regression head ρ
        # --------------------------------------------------

        reg_layers = []

        prev_dim = pooled_dim

        for hidden_dim in self.reg_hidden_dims:
            reg_layers.append(nn.Linear(prev_dim, hidden_dim))
            reg_layers.append(activation_layer())

            if dropout > 0:
                reg_layers.append(nn.Dropout(dropout))

            prev_dim = hidden_dim

        reg_layers.append(nn.Linear(prev_dim, output_dim))

        self.regression_head = nn.Sequential(*reg_layers)

    def pool_points(self, x: torch.Tensor) -> torch.Tensor:

        if self.pooling == "mean":
            return x.mean(dim=1)

        if self.pooling == "max":
            return x.max(dim=1).values

        if self.pooling == "mean_max":
            mean_x = x.mean(dim=1)
            max_x = x.max(dim=1).values
            return torch.cat([mean_x, max_x], dim=-1)

        raise RuntimeError(f"Unsupported pooling mode: {self.pooling}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                "DeepSetsRegressor expects input with shape "
                "(batch_size, n_points, point_dim), "
                f"but received {tuple(x.shape)}."
            )

        point_embeddings = self.point_encoder(x)
        pooled_embedding = self.pool_points(point_embeddings)

        return self.regression_head(pooled_embedding)