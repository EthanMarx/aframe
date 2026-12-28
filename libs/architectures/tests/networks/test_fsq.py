import math

import pytest
import torch
from architectures.networks import FSQ


@pytest.fixture(params=[[8, 5, 5, 5], [4, 3], [2]])
def levels(request):
    return request.param


@pytest.fixture(params=[1, 3])
def num_codebooks(request):
    return request.param


def test_tokens_and_codes_are_inverses(levels):
    fsq = FSQ(16, levels)
    tokens = torch.arange(fsq.codebook_size)
    codes = fsq.tokens_to_codes(tokens)

    assert fsq.codebook_size == math.prod(levels)
    assert codes.shape == (fsq.codebook_size, len(levels))
    assert codes.abs().max() <= 1
    # every token has its own code
    assert len(codes.unique(dim=0)) == fsq.codebook_size
    assert torch.equal(fsq.codes_to_tokens(codes), tokens)


def test_quantize_reaches_exactly_the_levels(levels):
    fsq = FSQ(16, levels)
    # far enough to saturate the bound at both ends
    z = torch.linspace(-20, 20, 10001)[:, None].expand(-1, len(levels))
    codes = fsq.quantize(z)
    for i, level in enumerate(levels):
        values = codes[:, i].unique()
        assert len(values) == level
        half_width = level // 2
        expected = (torch.arange(level) - half_width) / half_width
        torch.testing.assert_close(values, expected)


def test_forward(levels, num_codebooks):
    batch, dim, time = 4, 16, 32
    fsq = FSQ(dim, levels, num_codebooks)
    z_q, tokens = fsq(torch.randn(batch, dim, time))

    shape = (batch, time)
    if num_codebooks > 1:
        shape += (num_codebooks,)
    assert z_q.shape == (batch, dim, time)
    assert tokens.shape == shape
    assert tokens.min() >= 0
    assert tokens.max() < fsq.codebook_size
    # the tokens hold everything that the decoder gets
    torch.testing.assert_close(fsq.decode(tokens), z_q)


def test_gradient_passes_through_rounding():
    fsq = FSQ(16, [8, 5, 5, 5])
    z = torch.randn(2, 16, 32, requires_grad=True)
    fsq(z)[0].square().sum().backward()
    assert z.grad.abs().sum() > 0
    assert fsq.project_in.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "kwargs", [{"levels": []}, {"levels": [5, 1]}, {"num_codebooks": 0}]
)
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        FSQ(**{"dim": 16, "levels": [5, 5], **kwargs})
