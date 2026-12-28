import torch

from train.data.autoencoder.clean_signal import CleanSignalAframeDataset
from train.data.base import BaseAframeDataset

Tensor = torch.Tensor


class MaskedPretrainingAframeDataset(CleanSignalAframeDataset):
    """
    Noisy strain together with the signal in it, both whitened with the same
    ASDs, for pretraining a model to predict the signal's tokens.

    Signals are sampled as in `CleanSignalAframeDataset`, which trains the
    tokenizer. A fraction `1 - waveform_prob` of training samples are only
    noise, and their signal is exactly zero.
    """

    @torch.no_grad()
    def inject(
        self, X: Tensor, waveforms: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        X, asds = self.asd_estimator(X)
        X = self.inverter(X)
        X = self.reverser(X)
        signals = self.sample_signals(X, asds, waveforms)
        return self.whitener(X + signals, asds), self.whitener(signals, asds)

    def build_val_batches(
        self, background: Tensor, signals: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        Returns the background, and each view of the signals injected into it.
        Whitening is linear, so their difference is the whitened signals.
        """
        # `inject_views` returns the signals without the background
        X_bg, X_signal, asds = BaseAframeDataset.build_val_batches(
            self, background, signals
        )
        X_bg = self.whitener(X_bg, asds)
        X_signal = torch.stack([self.whitener(X, asds) for X in X_signal])
        return X_bg, X_bg + X_signal
