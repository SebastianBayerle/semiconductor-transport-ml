import torch
import torch.nn as nn
import pytorch_lightning as pl


class RegressionModule(pl.LightningModule):
    """
    LightningModule for standard supervised regression.

    Expects model(x) -> prediction
    Uses MSE loss.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        exclude_bias_and_norm_from_weight_decay: bool = False,
    ):
        super().__init__()

        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.exclude_bias_and_norm_from_weight_decay = exclude_bias_and_norm_from_weight_decay
        self.loss_fn = nn.MSELoss()

        self.save_hyperparameters(ignore=["model"])

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch

        pred = self(x)
        loss = self.loss_fn(pred, y)

        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch

        pred = self(x)
        loss = self.loss_fn(pred, y)

        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)

        return loss

    def configure_optimizers(self):
        parameters = self.parameters()
        if self.exclude_bias_and_norm_from_weight_decay:
            # Inspect the owning module so LayerNorm weights are excluded as
            # well as biases (including attention's in_proj_bias/bias_k/bias_v).
            no_decay_ids = {
                id(parameter)
                for module in self.modules()
                for name, parameter in module.named_parameters(recurse=False)
                if isinstance(module, nn.LayerNorm)
                or name == "bias" or name.endswith("_bias") or name.startswith("bias_")
            }
            decay, no_decay = [], []
            for parameter in self.parameters():
                if parameter.requires_grad:
                    group = no_decay if id(parameter) in no_decay_ids else decay
                    group.append(parameter)
            # self.parameters() deduplicates shared parameters. Each trainable
            # parameter therefore belongs to exactly one optimizer group.
            parameters = []
            if decay:
                parameters.append({"params": decay, "weight_decay": self.weight_decay})
            if no_decay:
                parameters.append({"params": no_decay, "weight_decay": 0.0})
        return torch.optim.AdamW(
            parameters,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
    def test_step(self, batch, batch_idx):
        x, y = batch
    
        pred = self(x)
        loss = self.loss_fn(pred, y)
    
        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
    
        return loss
