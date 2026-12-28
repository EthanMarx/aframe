import pytest
import torch
from architectures.pretraining import MaskedTokenTransformer

NUM_STEPS = 32


def make_arch(**kwargs):
    defaults = {
        "num_ifos": 2,
        "sample_rate": 512,
        "kernel_length": 0.5,
        "num_tokens": 15,
        "dim": 16,
        "num_layers": 2,
        "num_heads": 2,
        # 8 samples per token
        "embed_layers": [1, 1],
        "embed_kernel_size": 3,
    }
    return MaskedTokenTransformer(**{**defaults, **kwargs}).eval()


def test_shapes():
    arch = make_arch()
    assert arch.num_steps == NUM_STEPS
    X = torch.randn(3, 2, 256)
    assert arch(X).shape == (3, 2 * NUM_STEPS, 15)
    assert arch.features(X).shape == (3, 2 * NUM_STEPS, 16)


@pytest.mark.parametrize("num_local_layers", [1, 2])
def test_local_layers_separate_ifos(num_local_layers):
    arch = make_arch(num_local_layers=num_local_layers)
    X = torch.randn(3, 2, 256)
    other = X.clone()
    other[:, 1] = torch.randn(3, 256)
    first, first_other = (arch(x)[:, :NUM_STEPS] for x in (X, other))
    # only when all layers are local
    assert torch.allclose(first, first_other) == (num_local_layers == 2)


def test_masked_strain_is_hidden():
    arch = make_arch()
    X = torch.randn(3, 2, 256)
    mask = torch.zeros(3, 2 * NUM_STEPS, dtype=torch.bool)
    # the second interferometer's positions 4 to 9
    mask[:, NUM_STEPS + 4 : NUM_STEPS + 10] = True
    other = X.clone()
    other[:, 1, 4 * 8 : 10 * 8] = 100

    def run(x):
        return arch(x, mask, torch.Generator().manual_seed(0))

    assert torch.equal(run(X), run(other))
    assert not torch.allclose(run(X), arch(X))

    # samples right outside of the mask are visible
    other[:, 1, 10 * 8] = 100
    assert not torch.allclose(run(X), run(other))


def test_export_with_dynamic_batch_size():
    arch = make_arch(num_local_layers=1)
    exported = torch.export.export(
        arch,
        (torch.randn(4, 2, 256),),
        dynamic_shapes=({0: torch.export.Dim.AUTO},),
    ).module()
    X = torch.randn(7, 2, 256)
    torch.testing.assert_close(exported(X), arch(X))


@pytest.mark.parametrize(
    "kwargs",
    [{"kernel_length": 0.51}, {"num_heads": 3}, {"num_local_layers": 3}],
)
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError, match="must be"):
        make_arch(**kwargs)
