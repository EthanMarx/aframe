import torch
from ml4gw.utils.slicing import sample_kernels

from train.data.base import BaseAframeDataset

Tensor = torch.Tensor


class CleanSignalAframeDataset(BaseAframeDataset):
    """
    Whitened signals without any noise, for training a tokenizer.

    The background is only used to estimate the ASDs that signals are whitened
    with and scaled to their SNRs by, so signals look the same as they do
    within whitened strain. A fraction `1 - waveform_prob` of training samples
    have no signal and are exactly zero, so that the tokenizer learns to
    represent silence.
    """

    def sample_signals(
        self, X: Tensor, asds: Tensor, waveforms: Tensor | None = None
    ) -> Tensor:
        """
        Signals to add to each sample of the background `X`, before whitening.
        They're zero for the samples that don't get one.
        """
        if self.waveforms_from_disk and waveforms is None:
            raise ValueError(
                "Waveforms should be passed to the `inject` method "
                "if waveforms are being loaded from disk, got None"
            )

        signals = torch.zeros_like(X)
        mask = torch.rand(len(X), device=X.device) < self.hparams.waveform_prob
        N = mask.sum().item()
        if not N:
            return signals

        if self.waveforms_from_disk:
            idx = torch.randperm(len(waveforms))[:N]
            waveforms = waveforms[idx].to(X.device).float()
            hc, hp = waveforms[:, 0], waveforms[:, 1]
        else:
            hc, hp = self.waveform_sampler.sample(X[mask])

        dec, psi, phi = self.sample_extrinsic(X[mask])
        snrs = self.snr_sampler.sample((N,)).to(X.device)
        responses = self.projector(
            dec, psi, phi, snrs, asds[mask], cross=hc, plus=hp
        )
        # If we're loading waveforms from disk, we'll have sliced
        # the waveforms already in `on_before_batch_transfer`
        if not self.waveforms_from_disk:
            responses = self.slice_waveforms(responses)
        signals[mask] = sample_kernels(
            responses, kernel_size=X.size(-1), coincident=True
        )
        return signals

    @torch.no_grad()
    def inject(
        self, X: Tensor, waveforms: Tensor | None = None
    ) -> tuple[Tensor, None]:
        X, asds = self.asd_estimator(X)
        signals = self.sample_signals(X, asds, waveforms)
        return self.whitener(signals, asds), None

    def inject_views(self, X: Tensor, signals: Tensor) -> Tensor:
        return super().inject_views(torch.zeros_like(X), signals)

    def build_val_batches(
        self, background: Tensor, signals: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        Returns silence in place of background, and each view of the signals
        """
        _, X, asds = super().build_val_batches(background, signals)
        X = torch.stack([self.whitener(view, asds) for view in X])
        return torch.zeros_like(X[0]), X
