"""Finite Scalar Quantization

Adapted from Mentzer et al. 2023, "Finite Scalar Quantization: VQ-VAE Made
Simple" (https://arxiv.org/abs/2309.15505).
"""

import math
from collections.abc import Sequence

import torch
from torch import Tensor


def round_ste(z: Tensor) -> Tensor:
    """Round with a straight-through gradient."""
    return z + (z.round() - z).detach()


class FSQ(torch.nn.Module):
    """
    Finite Scalar Quantizer.

    Projects each time step to `len(levels)` channels, bounds channel `i`,
    and rounds it to one of `levels[i]` values. The codebook is the product
    grid of those values, so there are no codebook parameters to learn and no
    auxiliary losses.

    Args:
        dim:
            Number of channels of the input and output
        levels:
            Number of quantization levels of each FSQ channel. The codebook
            size is their product.
        num_codebooks:
            Number of independent groups of FSQ channels, each of which uses
            `levels` and yields its own token at each time step
        eps:
            Slack in the bound, so that saturated channels round to the
            extreme levels rather than past them
    """

    def __init__(
        self,
        dim: int,
        levels: Sequence[int],
        num_codebooks: int = 1,
        eps: float = 1e-3,
    ) -> None:
        super().__init__()
        levels = [int(level) for level in levels]
        if not levels or min(levels) < 2:
            raise ValueError(
                f"levels must be non-empty and all at least 2, got {levels}"
            )
        if num_codebooks < 1:
            raise ValueError(
                f"num_codebooks must be at least 1, got {num_codebooks}"
            )
        self.levels = levels
        self.num_codebooks = num_codebooks
        self.codebook_size = math.prod(levels)
        self.eps = eps

        # place value of each channel in a token, which is a number whose
        # digits are the channels' levels
        basis = [math.prod(levels[:i]) for i in range(len(levels))]
        self.register_buffer("_levels", torch.tensor(levels), persistent=False)
        self.register_buffer("_basis", torch.tensor(basis), persistent=False)

        code_dim = len(levels) * num_codebooks
        self.project_in = torch.nn.Linear(dim, code_dim)
        self.project_out = torch.nn.Linear(code_dim, dim)

    def bound(self, z: Tensor) -> Tensor:
        """Squash `z` so that channel `i` rounds to `levels[i]` integers."""
        half_range = (self._levels - 1) * (1 + self.eps) / 2
        # An even number of levels can't be symmetric about 0, e.g. 4 levels
        # are {-2, -1, 0, 1}, so shift the range by half a level
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half_range)
        return torch.tanh(z + shift) * half_range - offset

    def quantize(self, z: Tensor) -> Tensor:
        """Quantize `(..., len(levels))` to a grid within [-1, 1]."""
        return round_ste(self.bound(z)) / (self._levels // 2)

    def codes_to_tokens(self, codes: Tensor) -> Tensor:
        """
        Map `(..., len(levels))` quantized values to integers between 0 and
        `codebook_size - 1`
        """
        half_width = self._levels // 2
        digits = (codes * half_width + half_width).round().long()
        return (digits * self._basis).sum(-1)

    def tokens_to_codes(self, tokens: Tensor) -> Tensor:
        """Inverse of `codes_to_tokens`"""
        half_width = self._levels // 2
        digits = (tokens[..., None] // self._basis) % self._levels
        return (digits - half_width) / half_width

    def decode(self, tokens: Tensor) -> Tensor:
        """
        Map tokens from `forward` to the quantized features that `forward`
        returned with them
        """
        if self.num_codebooks == 1:
            tokens = tokens[..., None]
        codes = self.tokens_to_codes(tokens).flatten(-2)
        return self.project_out(codes).transpose(1, 2)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """
        Args:
            z: Features of shape `(batch, dim, time)`

        Returns:
            The quantized features, with the shape of `z`, and integer tokens
            of shape `(batch, time)`, with a trailing `num_codebooks`
            dimension if there is more than one
        """
        z = self.project_in(z.transpose(1, 2))
        # quantize in full precision, for stable rounding when training
        # with mixed precision
        with torch.autocast(device_type=z.device.type, enabled=False):
            codes = z.float().unflatten(
                -1, (self.num_codebooks, len(self.levels))
            )
            codes = self.quantize(codes)
            tokens = self.codes_to_tokens(codes)
        if self.num_codebooks == 1:
            tokens = tokens.squeeze(-1)
        z = self.project_out(codes.flatten(-2).to(z.dtype))
        return z.transpose(1, 2), tokens
