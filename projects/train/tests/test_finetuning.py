from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from architectures.pretraining import (
    MaskedTokenTransformer,
    SupervisedTokenTransformer,
)
from architectures.supervised import SupervisedTimeDomainResNet
from train.metrics import TimeSlideAUROC
from train.model import PretrainedAframe
from train.model.pretraining import PREPROCESSING_ARGS

KERNEL_SIZE = 256
ARCH_ARGS = {
    "num_ifos": 2,
    "sample_rate": 512,
    "kernel_length": 0.5,
    "dim": 16,
    "num_layers": 2,
    "num_heads": 2,
    "num_local_layers": 1,
    "embed_layers": [1, 1],
    "embed_kernel_size": 3,
}
DATA_ARGS = dict.fromkeys(PREPROCESSING_ARGS, 1) | {"ifos": ["H1", "L1"]}


@pytest.fixture
def pretrained():
    return MaskedTokenTransformer(num_tokens=25, **ARCH_ARGS).eval()


@pytest.fixture
def checkpoint(tmp_path, pretrained):
    path = tmp_path / "best.ckpt"
    weights = {f"model.{k}": v for k, v in pretrained.state_dict().items()}
    # pretraining checkpoints also have the tokenizer
    weights["tokenizer.weight"] = torch.zeros(1)
    torch.save(
        {"state_dict": weights, "datamodule_hyper_parameters": DATA_ARGS},
        path,
    )
    return str(path)


def make_model(checkpoint, **arch_args):
    return PretrainedAframe(
        SupervisedTokenTransformer(**{**ARCH_ARGS, **arch_args}),
        metric=TimeSlideAUROC(max_fpr=1e-3, stride=0.5, pool_length=8),
        learning_rate=1e-3,
        pct_lr_ramp=0.1,
        weight_decay=0.01,
        pretrained_checkpoint=checkpoint,
        pretrained_lr_scale=0.3,
    )


def test_starts_from_pretrained_weights(checkpoint, pretrained):
    X = torch.randn(3, 2, KERNEL_SIZE)
    model = make_model(checkpoint).eval()
    features = pretrained.features(X).mean(1)
    torch.testing.assert_close(model.model.embed(X), features)
    assert model(X).shape == (3, 1)

    scratch = make_model(None).eval()
    assert not torch.allclose(scratch.model.embed(X), features)


@pytest.mark.parametrize("num_layers", [1, 3])
def test_mismatched_architecture(checkpoint, num_layers):
    with pytest.raises(RuntimeError, match="blocks"):
        make_model(checkpoint, num_layers=num_layers)


def test_checks_data(checkpoint):
    data_args = SimpleNamespace(datamodule=SimpleNamespace(hparams=DATA_ARGS))
    other_args = SimpleNamespace(
        datamodule=SimpleNamespace(hparams={**DATA_ARGS, "highpass": 20})
    )
    model = make_model(checkpoint)
    model._trainer = data_args
    model.setup("fit")
    model._trainer = other_args
    with pytest.raises(ValueError, match="pretrained model.*highpass=1"):
        model.setup("fit")

    # nothing to match without pretraining
    model = make_model(None)
    model._trainer = other_args
    model.setup("fit")


@pytest.mark.parametrize("use_checkpoint, scale", [(True, 0.3), (False, 1.0)])
def test_learning_rates(checkpoint, use_checkpoint, scale):
    model = make_model(checkpoint if use_checkpoint else None)
    model._trainer = SimpleNamespace(
        world_size=1, estimated_stepping_batches=100
    )
    config = model.configure_optimizers()
    head, rest = config["optimizer"].param_groups
    assert {id(p) for p in head["params"]} == {
        id(p) for p in model.model.head.parameters()
    }
    assert len(head["params"]) + len(rest["params"]) == len(
        list(model.model.parameters())
    )
    assert head["max_lr"] == pytest.approx(1e-3)
    assert rest["max_lr"] == pytest.approx(1e-3 * scale)
    assert rest["lr"] == pytest.approx(head["lr"] * scale)


def test_training_reduces_loss(checkpoint):
    torch.manual_seed(0)
    model = make_model(checkpoint)
    X = torch.randn(16, 2, KERNEL_SIZE)
    y = (torch.arange(16) % 2).float()[:, None]
    X = X * (1 + y[..., None])
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3)
    losses = []
    for _ in range(30):
        loss = model.train_step((X, y))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


@pytest.mark.parametrize(
    "config, arch, args",
    [
        (
            "configs/fsq_classifier.yaml",
            SupervisedTokenTransformer,
            ["--model.pretrained_checkpoint=null"],
        ),
        ("train.yaml", SupervisedTimeDomainResNet, []),
    ],
)
def test_config_builds_model(tmp_path, monkeypatch, config, arch, args):
    """The configs work, given what the pipeline fills in"""
    from train.cli import AframeCLI
    from train.data import BaseAframeDataset
    from train.model import AframeBase

    # stands in for reading the right pad and length of the waveforms
    for module in ("loader", "sampler"):
        monkeypatch.setattr(
            f"train.data.waveforms.{module}.check_waveform_files",
            lambda *_: (2.0, 16384),
        )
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
    cli = AframeCLI(
        AframeBase,
        BaseAframeDataset,
        subclass_mode_model=True,
        subclass_mode_data=True,
        run=False,
        args=["--config", str(Path(__file__).parents[1] / config)]
        + [f"--data.{k}={v}" for k, v in data_args.items()]
        + [
            f"--trainer.logger.save_dir={tmp_path}",
            "--trainer.accelerator=cpu",
            *args,
        ],
    )
    assert type(cli.model.model) is arch
    assert cli.model.model(torch.randn(2, 2, 3072)).shape == (2, 1)
