from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from architectures.autoencoder import FSQAutoencoder
from ml4gw.distributions import Cosine, LogUniform
from train.data.autoencoder import CleanSignalAframeDataset
from train.metrics import CodebookUsage, RelativeSquaredError
from train.model import FSQTokenizer

SAMPLE_RATE = 512
KERNEL_LENGTH = 1.5
FDURATION = 1
ASD_LENGTH = 8
LEFT_PAD, RIGHT_PAD = 0.25, 0.05


class BurstSampler:
    """
    Stands in for a `WaveformSampler`, with waveforms that are short bursts
    at the time of the merger
    """

    right_pad = 2.0

    def sample(self, X):
        t = torch.arange(8 * SAMPLE_RATE) / SAMPLE_RATE - 6
        burst = 1e-21 * torch.exp(-((t / 0.005) ** 2))
        burst = burst * torch.cos(2 * torch.pi * 100 * t)
        burst = burst.expand(len(X), -1)
        return burst, burst


def make_dataset(waveform_prob=1.0):
    dataset = CleanSignalAframeDataset(
        background_dir="background",
        waveforms_dir="waveforms",
        ifos=["H1", "L1"],
        sample_rate=SAMPLE_RATE,
        dec=Cosine(),
        psi=torch.distributions.Uniform(0, torch.pi),
        phi=torch.distributions.Uniform(0, 2 * torch.pi),
        batches_per_epoch=1,
        num_files_per_batch=1,
        waveform_sampler=BurstSampler(),
        batch_size=64,
        kernel_length=KERNEL_LENGTH,
        fduration=FDURATION,
        asd_length=ASD_LENGTH,
        waveform_prob=waveform_prob,
        left_pad=LEFT_PAD,
        right_pad=RIGHT_PAD,
        highpass=32,
        snr_sampler=LogUniform(4.0, 100.0),
        valid_stride=0.5,
        num_valid_views=3,
    )
    dataset.build_transforms()
    return dataset


def make_background(*shape):
    return 1e-21 * torch.randn(*shape)


@pytest.fixture
def background():
    length = KERNEL_LENGTH + FDURATION + ASD_LENGTH
    return make_background(64, 2, int(length * SAMPLE_RATE))


def merger_times(X):
    """Time from the start of the kernel to each sample's loudest point"""
    return X.square().sum(-2).argmax(-1) / SAMPLE_RATE


def test_inject_places_signals_within_pads(background):
    X, y = make_dataset().inject(background)
    assert y is None
    assert X.shape == (64, 2, KERNEL_LENGTH * SAMPLE_RATE)
    times = merger_times(X)
    # detectors see the signal up to 21 ms away from the geocenter,
    # and the waveform oscillates within its envelope
    tol = 0.03
    assert times.min() >= LEFT_PAD - tol
    assert times.max() <= KERNEL_LENGTH - RIGHT_PAD + tol
    # and signals are spread over that range
    assert times.max() - times.min() > 0.8


def test_inject_scales_signals_to_snr(background):
    """
    The background has the ASD that signals are whitened with, so a whitened
    signal's norm is its SNR
    """
    dataset = make_dataset()
    dataset.snr_sampler = LogUniform(19.99, 20.01)
    X, _ = dataset.inject(background)
    snrs = X.square().sum((1, 2)).sqrt()
    torch.testing.assert_close(
        snrs, torch.full_like(snrs, 20), rtol=0.1, atol=0
    )


@pytest.mark.parametrize("waveform_prob", [0.0, 0.5])
def test_samples_without_waveforms_are_silent(background, waveform_prob):
    X, _ = make_dataset(waveform_prob).inject(background)
    silent = (X == 0).all(-1).all(-1)
    if waveform_prob == 0:
        assert silent.all()
    else:
        assert 0.2 < silent.float().mean() < 0.8


def test_validation_views_have_no_noise():
    dataset = make_dataset()
    # 5 windows, spaced by valid_stride
    length = KERNEL_LENGTH + FDURATION + ASD_LENGTH + 4 * 0.5
    background = make_background(2, int(length * SAMPLE_RATE))
    hc, hp = dataset.waveform_sampler.sample(torch.zeros(5))
    signals = torch.stack([hc, hp], dim=1)

    silence, X = dataset.build_val_batches(background, signals)
    assert X.shape == (3, 5, 2, KERNEL_LENGTH * SAMPLE_RATE)
    assert silence.shape == X.shape[1:]
    assert not silence.any()

    # views run from the latest merger to the earliest
    middle = (LEFT_PAD + KERNEL_LENGTH - RIGHT_PAD) / 2
    expected = [LEFT_PAD, middle, KERNEL_LENGTH - RIGHT_PAD]
    times = merger_times(X)
    for view, time in zip(times, sorted(expected), strict=True):
        assert (view - time).abs().max() < 0.03

    # with no signal there's nothing left, so nothing else was added
    _, X = dataset.build_val_batches(background, torch.zeros_like(signals))
    assert not X.any()


def test_relative_squared_error():
    metric = RelativeSquaredError()
    target = torch.randn(4, 2, 128)
    metric.update(0.9 * target, target)
    metric.update(torch.zeros_like(target), torch.zeros_like(target))
    torch.testing.assert_close(metric.compute(), torch.tensor(0.01))


def test_codebook_usage():
    metric = CodebookUsage(10)
    metric.update(torch.tensor([[0, 1], [2, 3]]))
    metric.update(torch.tensor([0, 1, 2, 3]))
    usage = metric.compute()
    torch.testing.assert_close(usage["usage"], torch.tensor(0.4))
    torch.testing.assert_close(usage["perplexity"], torch.tensor(4.0))


@pytest.fixture
def tokenizer():
    arch = FSQAutoencoder(
        num_ifos=2,
        sample_rate=SAMPLE_RATE,
        kernel_length=KERNEL_LENGTH,
        levels=[5, 5],
        layers=[1, 1],
        kernel_size=3,
    )
    return FSQTokenizer(arch, learning_rate=1e-3, pct_lr_ramp=0.1)


def test_tokenizer_learns(tokenizer):
    torch.manual_seed(0)
    X = torch.randn(4, 2, int(KERNEL_LENGTH * SAMPLE_RATE))
    optimizer = torch.optim.AdamW(tokenizer.parameters(), 1e-3)
    losses = []
    for _ in range(20):
        loss = tokenizer.train_step((X, None)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.9 * losses[0]


def test_validation_logs_metrics(tokenizer):
    logged = {}
    tokenizer.log = lambda name, value, **_: logged.update({name: value})
    tokenizer.eval()
    X = torch.randn(3, 5, 2, int(KERNEL_LENGTH * SAMPLE_RATE))
    tokenizer.on_validation_epoch_start()
    with torch.no_grad():
        tokenizer.validation_step((0, None, X), 0)
    tokenizer.on_validation_epoch_end()

    X_hat, _ = tokenizer(X.flatten(0, 1))
    error = (X_hat - X.flatten(0, 1)).square()
    torch.testing.assert_close(logged["valid_loss"].compute(), error.mean())
    torch.testing.assert_close(
        logged["valid_relative_error"].compute(),
        error.sum() / X.square().sum(),
    )
    assert 0 < logged["valid_codebook_usage"] <= 1
    assert 1 <= logged["valid_codebook_perplexity"] <= 25
    # ready for the next epoch
    assert not tokenizer.codebook_usage.counts.any()


def test_config_parses():
    """The config's arguments exist, given what the pipeline fills in"""
    from train.cli import AframeCLI
    from train.data import BaseAframeDataset
    from train.model import AframeBase

    class Parsed(Exception):
        pass

    class ParseOnly(AframeCLI):
        def instantiate_classes(self):
            raise Parsed(self.config.fit)

    path = Path(__file__).parents[1] / "configs" / "fsq_tokenizer.yaml"
    args = SimpleNamespace(
        background_dir="background",
        waveforms_dir="waveforms",
        ifos="[H1,L1]",
        sample_rate=2048,
        kernel_length=1.5,
        fduration=1,
        highpass=32,
        lowpass="null",
    )
    files = "waveform_sampler.init_args"
    with pytest.raises(Parsed) as parsed:
        ParseOnly(
            AframeBase,
            BaseAframeDataset,
            subclass_mode_model=True,
            subclass_mode_data=True,
            args=["fit", "--config", str(path)]
            + [f"--data.{k}={v}" for k, v in vars(args).items()]
            + [
                f"--data.{files}.val_waveform_files=[val.hdf5]",
                f"--data.{files}.training_waveform_files=[train.hdf5]",
                "--trainer.logger.save_dir=train",
            ],
        )
    arch = parsed.value.args[0].model.init_args.arch
    assert arch.class_path == "architectures.autoencoder.FSQAutoencoder"
    assert arch.init_args.sample_rate == 2048
    assert arch.init_args.kernel_length == 1.5
