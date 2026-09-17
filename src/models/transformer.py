import torch
import torch.nn as nn

class SetTransformerRegressor(nn.Module):
    def __init__(
        self,
        output_dim: int,
        point_dim: int = 2,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dim: int | None = None,
        dropout: float = 0.1,
        pooling: str = "mean_max",
        activation: str = "gelu",
        norm_first: bool = True,
    ):
        super().__init__()

        if pooling not in {"mean", "max", "mean_max"}:
            raise ValueError(
                f"Unknown pooling={pooling!r}. "
                "Choose from 'mean', 'max', or 'mean_max'."
            )

        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by "
                f"num_heads={num_heads}."
            )

        if activation not in {"relu", "gelu"}:
            raise ValueError(
                f"Unknown activation={activation!r}. "
                "Choose 'relu' or 'gelu'."
            )

        if feedforward_dim is None:
            feedforward_dim = 4 * hidden_dim

        self.pooling = pooling

        self.input_embedding = nn.Sequential(
            nn.Linear(point_dim, hidden_dim),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=norm_first,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )

        pooled_dim = (
            2 * hidden_dim
            if pooling == "mean_max"
            else hidden_dim
        )

        self.regression_head = nn.Sequential(
            nn.Linear(pooled_dim, 2 * hidden_dim),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, output_dim),
        )

    def pool_points(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pool over the point dimension.

        Parameters
        ----------
        x:
            Tensor with shape
            (batch_size, n_points, hidden_dim)

        Returns
        -------
        Tensor with shape
            (batch_size, hidden_dim)
        or
            (batch_size, 2 * hidden_dim)
        """
        if self.pooling == "mean":
            return x.mean(dim=1)

        if self.pooling == "max":
            return x.max(dim=1).values

        if self.pooling == "mean_max":
            mean_x = x.mean(dim=1)
            max_x = x.max(dim=1).values
            return torch.cat([mean_x, max_x], dim=-1)

        raise RuntimeError(
            f"Unsupported pooling mode: {self.pooling}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x:
            Input tensor with shape
            (batch_size, n_points, point_dim)

            For your case:
            (batch_size, n_temperature_points, 2)

        Returns
        -------
        Tensor with shape
            (batch_size, output_dim)
        """
        if x.ndim != 3:
            raise ValueError(
                "SetTransformerRegressor expects input with shape "
                "(batch_size, n_points, point_dim), "
                f"but received {tuple(x.shape)}."
            )

        point_embeddings = self.input_embedding(x)

        contextual_embeddings = self.transformer(
            point_embeddings
        )

        pooled_embedding = self.pool_points(
            contextual_embeddings
        )

        return self.regression_head(pooled_embedding)


class ConditionalSetTransformer(SetTransformerRegressor):
    """Shared set encoder with an accdon gate and two conditional regressors.

    ``forward`` returns raw class logits (positive means accdon=+1) plus the
    parameter predictions under each class hypothesis. Applying sigmoid to
    ``class_logits`` gives P(accdon=+1 | x).
    """

    def __init__(
        self,
        output_dim: int,
        point_dim: int = 2,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dim: int | None = None,
        dropout: float = 0.1,
        pooling: str = "mean_max",
        activation: str = "gelu",
        norm_first: bool = True,
        head_hidden_dim: int | None = None,
    ):
        super().__init__(
            output_dim=output_dim,
            point_dim=point_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
            pooling=pooling,
            activation=activation,
            norm_first=norm_first,
        )

        pooled_dim = 2 * hidden_dim if pooling == "mean_max" else hidden_dim
        head_hidden_dim = hidden_dim if head_hidden_dim is None else head_hidden_dim
        if head_hidden_dim <= 0:
            raise ValueError("head_hidden_dim must be positive.")
        activation_layer = nn.GELU if activation == "gelu" else nn.ReLU

        # Replace the parent's single regression head with three task heads.
        del self.regression_head
        self.classification_head = nn.Linear(pooled_dim, 1)

        def make_parameter_head():
            layers = [
                nn.Linear(pooled_dim, head_hidden_dim),
                activation_layer(),
            ]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(head_hidden_dim, output_dim))
            return nn.Sequential(*layers)

        self.positive_head = make_parameter_head()
        self.negative_head = make_parameter_head()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(
                "ConditionalSetTransformer expects input with shape "
                "(batch_size, n_points, point_dim), "
                f"but received {tuple(x.shape)}."
            )

        point_embeddings = self.input_embedding(x)
        contextual_embeddings = self.transformer(point_embeddings)
        pooled_embedding = self.pool_points(contextual_embeddings)
        return {
            "class_logits": self.classification_head(pooled_embedding).squeeze(-1),
            "positive_params": self.positive_head(pooled_embedding),
            "negative_params": self.negative_head(pooled_embedding),
        }
