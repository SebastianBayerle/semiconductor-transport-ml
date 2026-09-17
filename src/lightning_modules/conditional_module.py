"""Joint accdon classification and class-conditional parameter regression."""

import torch
import torch.nn.functional as F

from src.lightning_modules.regression_module import RegressionModule


class ConditionalRegressionModule(RegressionModule):
    """Train a gate and two regressors using the known class during training.

    Targets have shape ``(batch, 1 + D)`` and contain the 0/1 accdon label
    followed by D transformed (and optionally standardized) parameters.
    """

    def __init__(
        self,
        model,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        classification_loss_weight: float = 1.0,
        regression_loss_weight: float = 1.0,
        exclude_bias_and_norm_from_weight_decay: bool = True,
    ):
        super().__init__(
            model=model,
            lr=lr,
            weight_decay=weight_decay,
            exclude_bias_and_norm_from_weight_decay=exclude_bias_and_norm_from_weight_decay,
        )
        if classification_loss_weight < 0 or regression_loss_weight < 0:
            raise ValueError("Loss weights must be non-negative.")
        if classification_loss_weight == 0 and regression_loss_weight == 0:
            raise ValueError("At least one loss weight must be positive.")
        self.classification_loss_weight = classification_loss_weight
        self.regression_loss_weight = regression_loss_weight
        self.save_hyperparameters(
            {
                "classification_loss_weight": classification_loss_weight,
                "regression_loss_weight": regression_loss_weight,
            }
        )

    def compute_losses(self, outputs, target):
        if target.ndim != 2 or target.shape[1] < 2:
            raise ValueError("Conditional targets must have shape (batch, 1 + parameter_dim).")

        class_target = target[:, 0]
        parameters = target[:, 1:]
        logits = outputs["class_logits"]
        positive = outputs["positive_params"]
        negative = outputs["negative_params"]

        if logits.shape != class_target.shape:
            raise ValueError("Class logits and class targets must have matching shapes.")
        if positive.shape != parameters.shape or negative.shape != parameters.shape:
            raise ValueError("Both conditional predictions must match the parameter target shape.")

        class_loss = F.binary_cross_entropy_with_logits(logits, class_target)
        # Ground-truth routing: classifier confidence never suppresses regression
        # learning on difficult examples. The inactive expert gets zero gradient.
        selected = torch.where(class_target.bool()[:, None], positive, negative)
        regression_loss = F.mse_loss(selected, parameters)
        total_loss = (
            self.classification_loss_weight * class_loss
            + self.regression_loss_weight * regression_loss
        )
        accuracy = ((logits >= 0) == class_target.bool()).float().mean()
        return total_loss, class_loss, regression_loss, accuracy

    def _shared_step(self, batch, stage):
        x, target = batch
        outputs = self(x)
        total, class_loss, regression_loss, accuracy = self.compute_losses(outputs, target)
        self.log(f"{stage}_loss", total, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_class_loss", class_loss, on_step=False, on_epoch=True)
        self.log(f"{stage}_reg_loss", regression_loss, on_step=False, on_epoch=True)
        self.log(f"{stage}_class_accuracy", accuracy, on_step=False, on_epoch=True)
        return total

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")
