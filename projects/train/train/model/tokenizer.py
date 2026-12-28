import torch
from architectures.autoencoder import FSQAutoencoder
from torchmetrics import MeanSquaredError

from train.metrics import CodebookUsage, RelativeSquaredError
from train.model.base import AframeBase

Tensor = torch.Tensor


class FSQTokenizer(AframeBase):
    """
    Trains an autoencoder that turns strain into discrete tokens, by
    minimizing the mean squared error of its reconstruction.

    Meant to be trained on `train.data.autoencoder.CleanSignalAframeDataset`.

    Args:
        arch: Architecture to train
        learning_rate, pct_lr_ramp, weight_decay: See `AframeBase`
    """

    def __init__(
        self,
        arch: FSQAutoencoder,
        learning_rate: float,
        pct_lr_ramp: float,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(
            arch,
            metric=MeanSquaredError(),
            learning_rate=learning_rate,
            pct_lr_ramp=pct_lr_ramp,
            weight_decay=weight_decay,
        )
        self.relative_error = RelativeSquaredError()
        self.codebook_usage = CodebookUsage(arch.quantizer.codebook_size)

    def forward(self, X: Tensor) -> tuple[Tensor, Tensor]:
        """Returns the reconstruction and the tokens"""
        return self.model(X)

    def train_step(self, batch: tuple[Tensor, None]) -> Tensor:
        X, _ = batch
        X_hat, _ = self(X)
        # X_hat has the reduced precision of mixed-precision training
        return (X_hat.float() - X).square()

    def validation_step(self, batch: tuple[int, Tensor, Tensor], _) -> None:
        # the dataset has no noise, so there's no use for the background
        _, _, X = batch
        X = X.flatten(0, 1).contiguous()
        X_hat, tokens = self(X)
        X_hat = X_hat.float()

        self.metric.update(X_hat, X)
        self.relative_error.update(X_hat, X)
        self.codebook_usage.update(tokens)
        self.log("valid_loss", self.metric, prog_bar=True)
        self.log("valid_relative_error", self.relative_error)

    def on_validation_epoch_end(self) -> None:
        super().on_validation_epoch_end()
        # `self.log` can't log a metric that returns a dictionary
        for name, value in self.codebook_usage.compute().items():
            self.log(f"valid_codebook_{name}", value)
        self.codebook_usage.reset()
