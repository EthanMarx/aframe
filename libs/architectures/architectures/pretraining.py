import torch
from jaxtyping import Bool, Float
from ml4gw.nn.norm import GroupNorm1D
from ml4gw.nn.resnet.resnet_1d import NormLayer
from torch import Tensor

from architectures import Architecture
from architectures.autoencoder import ResNet1DEncoder
from architectures.networks import TransformerBlock
from architectures.supervised import SupervisedArchitecture


class StrainEmbedder(torch.nn.Module):
    """
    Turns one interferometer's strain into a sequence of features, with the
    convolutional layers of a ResNet
    """

    def __init__(
        self,
        dim: int,
        layers: list[int],
        kernel_size: int,
        norm_layer: NormLayer,
    ) -> None:
        super().__init__()
        self.encoder = ResNet1DEncoder(1, layers, kernel_size, norm_layer)
        self.proj = torch.nn.Linear(self.encoder.out_channels, dim)

    def forward(self, X: Tensor) -> Tensor:
        return self.proj(self.encoder(X).transpose(1, 2))


class MaskedTokenTransformer(Architecture):
    """
    Transformer that reads noisy strain and predicts the tokens that an
    `architectures.autoencoder.FSQAutoencoder` assigns to the signal in it.

    Each interferometer has its own embedder and sequence of positions, one
    for each of its tokens. The transformer reads the sequences one after
    another, in the same order as the tokenizer's tokens with `per_ifo`.

    Args:
        num_ifos:
            Number of interferometers
        sample_rate:
            Sample rate in Hz of the strain
        kernel_length:
            Length in seconds of the strain. Must be a whole number of tokens.
        num_tokens:
            Number of distinct tokens of the tokenizer
        dim:
            Number of features of each position in the transformer
        num_layers:
            Number of transformer layers
        num_heads:
            Number of attention heads
        num_local_layers:
            Number of transformer layers, starting from the first, in which
            positions only attend to others of the same interferometer
        embed_layers:
            Number of residual blocks in each layer of the embedders. Has to
            be as long as the tokenizer's `layers`, so that each position
            covers the same samples as a token.
        embed_kernel_size:
            Kernel size of the embedders' convolutions
        dropout:
            Dropout probability of the transformer
        norm_layer:
            Normalization layer of the embedders, by default `GroupNorm1D`.
            Batch norm isn't suitable, since a loud glitch in the training
            data changes the statistics that it uses at inference.
    """

    def __init__(
        self,
        num_ifos: int,
        sample_rate: float,
        kernel_length: float,
        num_tokens: int,
        dim: int,
        num_layers: int,
        num_heads: int,
        num_local_layers: int = 0,
        embed_layers: list[int] = (2, 2, 2),
        embed_kernel_size: int = 7,
        dropout: float = 0.0,
        norm_layer: NormLayer | None = None,
    ) -> None:
        super().__init__()
        if not 0 <= num_local_layers <= num_layers:
            raise ValueError(
                f"num_local_layers must be between 0 and {num_layers}, got "
                f"{num_local_layers}"
            )
        self.num_ifos = num_ifos
        self.num_tokens = num_tokens
        self.num_local_layers = num_local_layers

        self.embedders = torch.nn.ModuleList(
            StrainEmbedder(
                dim,
                list(embed_layers),
                embed_kernel_size,
                norm_layer or GroupNorm1D,
            )
            for _ in range(num_ifos)
        )
        self.samples_per_token = self.embedders[0].encoder.downsample_factor
        size = int(sample_rate * kernel_length)
        if size % self.samples_per_token:
            raise ValueError(
                f"The kernel is {size} samples long, which must be divisible "
                f"by the {self.samples_per_token} samples per token"
            )
        self.num_steps = size // self.samples_per_token

        # what the transformer sees at masked positions
        self.mask_emb = torch.nn.Parameter(torch.empty(dim))
        # interferometers share the embedding of time, so that attention can
        # relate the same time in each of them
        self.pos_emb = torch.nn.Parameter(torch.empty(1, self.num_steps, dim))
        self.ifo_emb = torch.nn.Parameter(torch.empty(num_ifos, dim))
        for emb in (self.mask_emb, self.pos_emb, self.ifo_emb):
            torch.nn.init.normal_(emb, std=0.02)

        self.drop = torch.nn.Dropout(dropout)
        self.blocks = torch.nn.ModuleList(
            TransformerBlock(dim, num_heads, dropout=dropout)
            for _ in range(num_layers)
        )
        self.ln_f = torch.nn.LayerNorm(dim)
        self.head = torch.nn.Linear(dim, num_tokens)

        ifo = torch.arange(num_ifos).repeat_interleave(self.num_steps)
        self.register_buffer(
            "same_ifo", ifo[:, None] == ifo[None], persistent=False
        )

    def mask_strain(
        self,
        X: Tensor,
        mask: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Replace the strain at masked positions with white noise"""
        mask = mask.unflatten(1, (self.num_ifos, self.num_steps))
        mask = mask.repeat_interleave(self.samples_per_token, dim=-1)
        noise = torch.randn(
            X.shape, generator=generator, device=X.device, dtype=X.dtype
        )
        return torch.where(mask, noise, X)

    def features(
        self,
        X: Float[Tensor, "batch num_ifos time"],
        mask: Bool[Tensor, "batch positions"] | None = None,
        generator: torch.Generator | None = None,
    ) -> Float[Tensor, "batch positions dim"]:
        """
        The transformer's output at each position. See `forward` for the
        arguments.
        """
        if mask is not None:
            # The embedders see further than a token to each side, so masking
            # their output alone would leave some of the strain visible
            X = self.mask_strain(X, mask, generator)
        x = torch.cat(
            [
                embedder(X[:, i : i + 1]) + self.ifo_emb[i]
                for i, embedder in enumerate(self.embedders)
            ],
            dim=1,
        )
        if mask is not None:
            x = torch.where(mask[..., None], self.mask_emb.to(x.dtype), x)
        x = self.drop(x + self.pos_emb.repeat(1, self.num_ifos, 1))
        for i, block in enumerate(self.blocks):
            local = i < self.num_local_layers
            x = block(x, attn_mask=self.same_ifo if local else None)
        return self.ln_f(x)

    def forward(
        self,
        X: Float[Tensor, "batch num_ifos time"],
        mask: Bool[Tensor, "batch positions"] | None = None,
        generator: torch.Generator | None = None,
    ) -> Float[Tensor, "batch positions num_tokens"]:
        """
        Args:
            X: Whitened strain
            mask:
                Positions to hide from the model. There are
                `num_ifos * num_steps` of them, with all of the first
                interferometer's first.
            generator:
                Random number generator for the noise that replaces the strain
                at masked positions

        Returns:
            Logits of the token at each position
        """
        return self.head(self.features(X, mask, generator))


class SupervisedTokenTransformer(
    MaskedTokenTransformer, SupervisedArchitecture
):
    """
    Classifier made of a `MaskedTokenTransformer` whose output layer, instead
    of predicting tokens, turns the average of its features over all positions
    into a detection statistic.

    All of its other weights have the same names and shapes as in a
    `MaskedTokenTransformer` with the same arguments, so they can come from
    pretraining. It takes the same arguments, except for `num_tokens`.
    """

    def __init__(
        self,
        num_ifos: int,
        sample_rate: float,
        kernel_length: float,
        dim: int,
        num_layers: int,
        num_heads: int,
        num_local_layers: int = 0,
        embed_layers: list[int] = (2, 2, 2),
        embed_kernel_size: int = 7,
        dropout: float = 0.0,
        norm_layer: NormLayer | None = None,
    ) -> None:
        super().__init__(
            num_ifos,
            sample_rate,
            kernel_length,
            num_tokens=1,
            dim=dim,
            num_layers=num_layers,
            num_heads=num_heads,
            num_local_layers=num_local_layers,
            embed_layers=embed_layers,
            embed_kernel_size=embed_kernel_size,
            dropout=dropout,
            norm_layer=norm_layer,
        )
        # nothing is masked in classification
        del self.mask_emb

    def embed(
        self, X: Float[Tensor, "batch num_ifos time"]
    ) -> Float[Tensor, "batch dim"]:
        """Average of the transformer's output over all positions"""
        return self.features(X).mean(1)

    def forward(
        self, X: Float[Tensor, "batch num_ifos time"]
    ) -> Float[Tensor, "batch 1"]:
        return self.head(self.embed(X))
