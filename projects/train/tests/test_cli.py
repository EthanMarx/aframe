from pathlib import Path

import pytest
from architectures.autoencoder import FSQAutoencoder
from train.cli import AframeCLI
from train.data import BaseAframeDataset
from train.model import AframeBase

ROOT = Path(__file__).parents[3]


@pytest.mark.parametrize(
    "config",
    ["projects/train/train.yaml", "projects/train/configs/fsq_tokenizer.yaml"],
)
def test_models_without_a_tokenizer(config, tmp_path, monkeypatch):
    # stands in for reading the right pad and length of the waveforms
    for module in ("loader", "sampler"):
        monkeypatch.setattr(
            f"train.data.waveforms.{module}.check_waveform_files",
            lambda *_: (2.0, 16384),
        )
    data_args = {
        "background_dir": tmp_path,
        "waveforms_dir": tmp_path,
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
        args=["--config", str(ROOT / config)]
        + [f"--data.{k}={v}" for k, v in data_args.items()]
        + [
            f"--trainer.logger.save_dir={tmp_path}",
            "--trainer.accelerator=cpu",
        ],
    )
    assert cli.datamodule.num_ifos == 2
    if "tokenizer" in config:
        assert isinstance(cli.model.model, FSQAutoencoder)
