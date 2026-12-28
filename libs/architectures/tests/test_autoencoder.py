import pytest
import torch
from architectures.autoencoder import FSQAutoencoder


@pytest.fixture(params=[True, False])
def per_ifo(request):
    return request.param


@pytest.fixture(params=[1, 2])
def num_codebooks(request):
    return request.param


def make_arch(**kwargs):
    defaults = {
        "num_ifos": 2,
        "sample_rate": 512,
        "kernel_length": 0.5,
        "levels": [5, 3],
        "layers": [1, 1],
        "kernel_size": 3,
    }
    return FSQAutoencoder(**{**defaults, **kwargs}).eval()


def test_shapes_and_decode(per_ifo, num_codebooks):
    arch = make_arch(per_ifo=per_ifo, num_codebooks=num_codebooks)
    X = torch.randn(3, 2, 256)
    X_hat, tokens = arch(X)

    # 8 samples per token
    shape = (3, 64 if per_ifo else 32)
    if num_codebooks > 1:
        shape += (num_codebooks,)
    assert X_hat.shape == X.shape
    assert tokens.shape == shape
    assert torch.equal(arch.encode(X), tokens)
    torch.testing.assert_close(arch.decode(tokens), X_hat)


def test_per_ifo_is_independent():
    """
    Each interferometer's outputs depend only on its own strain, and are in
    the interferometers' order
    """
    arch = make_arch(per_ifo=True)
    X = torch.randn(3, 2, 256)
    X_hat, tokens = arch(X)
    X_hat_flip, tokens_flip = arch(X.flip(1))
    torch.testing.assert_close(X_hat_flip, X_hat.flip(1))
    assert torch.equal(tokens_flip, tokens.roll(32, dims=1))

    X[:, 1] = 0
    X_hat_zero, tokens_zero = arch(X)
    torch.testing.assert_close(X_hat_zero[:, 0], X_hat[:, 0])
    assert torch.equal(tokens_zero[:, :32], tokens[:, :32])


@pytest.mark.parametrize("layers", [[2, 1], [1, 2, 1]])
def test_depth_sets_token_length(layers):
    arch = make_arch(layers=layers)
    X_hat, tokens = arch(torch.randn(1, 2, 256))
    assert X_hat.shape == (1, 2, 256)
    assert tokens.shape == (1, 2 * 256 // (4 * 2 ** (len(layers) - 1)))


def test_export_with_dynamic_batch_size(per_ifo):
    arch = make_arch(per_ifo=per_ifo)
    exported = torch.export.export(
        arch,
        (torch.randn(4, 2, 256),),
        dynamic_shapes=({0: torch.export.Dim.AUTO},),
    ).module()
    X = torch.randn(7, 2, 256)
    for actual, expected in zip(exported(X), arch(X), strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "kwargs", [{"kernel_length": 0.51}, {"kernel_size": 4}, {"layers": [1]}]
)
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError, match="must be"):
        make_arch(**kwargs)
