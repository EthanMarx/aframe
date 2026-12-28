import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from architectures.autoencoder import FSQAutoencoder
from architectures.pretraining import MaskedTokenTransformer
from ml4gw.distributions import Cosine, LogUniform
from train.data import MaskedPretrainingAframeDataset
from train.model import MaskedPretraining
from train.model.pretraining import PREPROCESSING_ARGS, span_mask

SAMPLE_RATE = 512
KERNEL_LENGTH = 1.5
KERNEL_SIZE = int(KERNEL_LENGTH * SAMPLE_RATE)
SAMPLE_SIZE = int((KERNEL_LENGTH + 1 + 8) * SAMPLE_RATE)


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
    dataset = MaskedPretrainingAframeDataset(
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
        fduration=1,
        asd_length=8,
        waveform_prob=waveform_prob,
        left_pad=0.25,
        right_pad=0.05,
        highpass=32,
        snr_sampler=LogUniform(4.0, 100.0),
        valid_stride=0.5,
        num_valid_views=3,
    )
    dataset.build_transforms()
    return dataset


def make_background(*shape):
    return 1e-21 * torch.randn(*shape)


def test_inject_returns_noisy_and_clean_signals():
    dataset = make_dataset(waveform_prob=0.5)
    X, signal = dataset.inject(make_background(64, 2, SAMPLE_SIZE))
    assert X.shape == signal.shape == (64, 2, KERNEL_SIZE)

    silent = (signal == 0).all(-1).all(-1)
    assert 0.2 < silent.float().mean() < 0.8
    # the noise is the same with or without a signal, however loud that is
    noise = X - signal
    for std in (noise[silent].std(), noise[~silent].std()):
        assert 0.8 < std < 1.2
    # and has nothing left of the signal
    corr = (noise * signal).sum((1, 2))[~silent]
    snr = signal.square().sum((1, 2)).sqrt()[~silent]
    assert (corr / snr).abs().max() < 5


def test_validation_differs_by_the_signal():
    dataset = make_dataset()
    background = make_background(2, SAMPLE_SIZE + 4 * SAMPLE_RATE // 2)
    hc, hp = dataset.waveform_sampler.sample(torch.zeros(5))
    signals = torch.stack([hc, hp], dim=1)

    X_bg, X_inj = dataset.build_val_batches(background, signals)
    assert X_bg.shape == (5, 2, KERNEL_SIZE)
    assert X_inj.shape == (3, *X_bg.shape)
    assert 0.8 < X_bg.std() < 1.2
    # mergers are at different times in each view
    times = (X_inj - X_bg).square().sum(-2).argmax(-1) / SAMPLE_RATE
    assert (times[0] - times[2]).abs().min() > 1

    X_bg, X_inj = dataset.build_val_batches(
        background, torch.zeros_like(signals)
    )
    assert torch.equal(X_inj, X_bg.expand_as(X_inj))


def test_span_mask():
    generator = torch.Generator().manual_seed(0)
    mask = span_mask(2000, 192, 0.05, 16, generator=generator)
    expected = 1 - 0.95**16
    # positions near the start have fewer chances to be masked
    assert abs(mask[:, 16:].float().mean() - expected) < 0.01

    # without random starts, there's one span
    mask = span_mask(3, 64, 0.0, 16)
    assert mask[:, :16].all()
    assert not mask[:, 16:].any()


def make_tokenizer(**kwargs):
    defaults = {"levels": [5, 5], "layers": [1, 1], "kernel_size": 3}
    return FSQAutoencoder(
        num_ifos=2,
        sample_rate=SAMPLE_RATE,
        kernel_length=KERNEL_LENGTH,
        **{**defaults, **kwargs},
    )


@pytest.fixture
def trained_tokenizer():
    """A tokenizer whose batch norms have statistics"""
    tokenizer = make_tokenizer()
    for _ in range(3):
        tokenizer(3 * torch.randn(8, 2, KERNEL_SIZE))
    return tokenizer.eval()


@pytest.fixture
def checkpoint(tmp_path, trained_tokenizer):
    path = tmp_path / "best.ckpt"
    state = trained_tokenizer.state_dict()
    data_args = make_dataset().hparams
    torch.save(
        {
            "state_dict": {f"model.{k}": v for k, v in state.items()},
            "datamodule_hyper_parameters": {
                name: data_args[name] for name in PREPROCESSING_ARGS
            },
        },
        path,
    )
    return str(path)


def make_model(checkpoint, tokenizer=None, **kwargs):
    arch = MaskedTokenTransformer(
        num_ifos=2,
        sample_rate=SAMPLE_RATE,
        kernel_length=KERNEL_LENGTH,
        **{
            "num_tokens": 25,
            "dim": 16,
            "num_layers": 1,
            "num_heads": 2,
            "embed_layers": [1, 1],
            "embed_kernel_size": 3,
            **kwargs,
        },
    )
    return MaskedPretraining(
        arch,
        tokenizer or make_tokenizer(),
        checkpoint,
        learning_rate=1e-3,
        pct_lr_ramp=0.1,
        weight_decay=0.01,
    )


def test_training_only_changes_the_model(checkpoint, trained_tokenizer):
    torch.manual_seed(0)
    model = make_model(checkpoint)
    before = copy.deepcopy(model.tokenizer.state_dict())
    signal = 3 * torch.randn(4, 2, KERNEL_SIZE)
    batch = signal + torch.randn_like(signal), signal

    optimizer = torch.optim.AdamW(model.optimizer_params(), 3e-3)
    losses = []
    for _ in range(30):
        model.train()
        loss = model.compute_loss_fn(**model.train_step(batch))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.9 * losses[0]

    assert model.model.training
    assert not any(m.training for m in model.tokenizer.modules())
    for name, value in model.tokenizer.state_dict().items():
        assert torch.equal(value, before[name])
    assert torch.equal(
        model.tokenize(signal), trained_tokenizer.encode(signal)
    )


def test_loss_weights(checkpoint):
    model = make_model(checkpoint)
    loss = model.compute_loss_fn(
        train_masked_loss=torch.tensor(1.0),
        train_visible_loss=torch.tensor(2.0),
    )
    assert loss == 1 + 4 * 2


def test_optimizer_params(checkpoint):
    model = make_model(checkpoint)
    decay, no_decay = (group["params"] for group in model.optimizer_params())
    names = {id(p): name for name, p in model.model.named_parameters()}
    assert len(decay) + len(no_decay) == len(names)
    assert {names[id(p)] for p in decay} == {
        "blocks.0.qkv.weight",
        "blocks.0.proj.weight",
        "blocks.0.mlp.0.weight",
        "blocks.0.mlp.2.weight",
        "head.weight",
    }


def validate(model, X_bg, X_inj):
    logged = {}
    model.log = lambda name, value, **_: logged.update({name: value})
    model.eval()
    model.on_validation_epoch_start()
    with torch.no_grad():
        model.validation_step((0, X_bg, X_inj), 0)
    model.on_validation_epoch_end()
    out = {}
    for name, value in logged.items():
        if not isinstance(value, torch.Tensor):
            metric, value = value, value.compute()
            metric.reset()
        out[name] = value.item()
    return out


def test_validation_is_repeatable(checkpoint):
    model = make_model(checkpoint)
    X_bg = torch.randn(5, 2, KERNEL_SIZE)
    X_inj = X_bg + 3 * torch.randn(3, 5, 2, KERNEL_SIZE)
    logged = validate(model, X_bg, X_inj)
    assert set(logged) == {
        "valid_loss",
        "valid_visible_loss",
        "valid_noise_loss",
        "valid_accuracy",
        "valid_baseline_loss",
    }
    assert 0 < logged["valid_baseline_loss"] <= math.log(25) + 1e-5
    torch.randn(1)
    assert validate(model, X_bg, X_inj) == logged


def test_checks_tokenizer_data(checkpoint):
    model = make_model(checkpoint)
    dataset = make_dataset()
    model._trainer = SimpleNamespace(datamodule=dataset)
    model.setup("fit")
    dataset.hparams.highpass = 20
    with pytest.raises(ValueError, match="highpass=32"):
        model.setup("fit")


@pytest.mark.parametrize(
    "tokenizer_args, arch_args, match",
    [
        ({"per_ifo": False}, {}, "per_ifo"),
        ({"num_codebooks": 2}, {}, "single codebook"),
        ({}, {"num_tokens": 30}, "tokens"),
        ({}, {"embed_layers": [1, 1, 1]}, "samples per token"),
    ],
)
def test_mismatched_tokenizer(checkpoint, tokenizer_args, arch_args, match):
    tokenizer = make_tokenizer(**tokenizer_args)
    with pytest.raises(ValueError, match=match):
        make_model(checkpoint, tokenizer, **arch_args)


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

    path = Path(__file__).parents[1] / "configs" / "fsq_pretraining.yaml"
    data_args = {
        "background_dir": "background",
        "waveforms_dir": "waveforms",
        "ifos": "[H1,L1]",
        "sample_rate": 2048,
        "kernel_length": 1.5,
        "fduration": 1,
        "highpass": 32,
        "lowpass": "null",
        "waveform_sampler.init_args.val_waveform_files": "[val.hdf5]",
        "waveform_sampler.init_args.training_waveform_files": "[train.hdf5]",
    }
    with pytest.raises(Parsed) as parsed:
        ParseOnly(
            AframeBase,
            BaseAframeDataset,
            subclass_mode_model=True,
            subclass_mode_data=True,
            args=["fit", "--config", str(path)]
            + [f"--data.{k}={v}" for k, v in data_args.items()]
            + [
                "--model.tokenizer_checkpoint=best.ckpt",
                "--trainer.logger.save_dir=train",
            ],
        )
    model = parsed.value.args[0].model.init_args
    for arch in (model.arch, model.tokenizer):
        assert arch.init_args.sample_rate == 2048
        assert arch.init_args.kernel_length == 1.5
