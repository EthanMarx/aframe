from collections.abc import Callable, Sequence

import torch
from jaxtyping import Float
from ml4gw.nn.autoencoder import ConvolutionalAutoencoder, SkipConnection
from ml4gw.nn.resnet.resnet_1d import BasicBlock, NormLayer, ResNet1D

from architectures import Architecture
from architectures.networks import FSQ

Tensor = Float[torch.Tensor, "batch channels time"]
Module = Callable[..., torch.nn.Module]


class AutoencoderArchitecture(Architecture):
    """
    Dummy class for registering available architectures
    for supervised learning problems. Supervised architectures
    are expected to return a single, real-valued logit
    corresponding to a detection statistic.
    """

    def forward(self, X: Tensor) -> Tensor:
        raise NotImplementedError


class ConvolutionalAutoencoder(
    ConvolutionalAutoencoder, AutoencoderArchitecture
):
    """
    Light wrapper around ml4gw convolutional autoencoder
    that ensures that
    1) `groups == num_ifos` so that information about each
        IFO doesn't leak to any of the others
    2) `decode_channels == None` so that it defaults to
        `num_ifos`
    """

    def __init__(
        self,
        num_ifos: int,
        sample_rate: float,
        kernel_length: float,
        encode_channels: Sequence[int],
        kernel_size: int,
        stride: int = 1,
        activation: Module = torch.nn.ReLU,
        output_activation: Module | None = None,
        norm: Module = torch.nn.BatchNorm1d,
        skip_connection: SkipConnection | None = None,
    ) -> None:
        super().__init__(
            in_channels=num_ifos,
            encode_channels=encode_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=num_ifos,
            activation=activation,
            output_activation=output_activation,
            norm=norm,
            decode_channels=None,
            skip_connection=skip_connection,
        )


class ResNet1DEncoder(torch.nn.Module):
    """
    The convolutional layers of ml4gw's `ResNet1D`, without the pooling over
    time and classification head that follow them.

    Time is downsampled by `4 * 2 ** (len(layers) - 1)`: by 2 in each of the
    initial convolution, the max pooling, and the residual layers after the
    first.
    """

    def __init__(
        self,
        in_channels: int,
        layers: list[int],
        kernel_size: int,
        norm_layer: NormLayer,
    ) -> None:
        super().__init__()
        resnet = ResNet1D(
            in_channels,
            layers=layers,
            classes=1,
            kernel_size=kernel_size,
            zero_init_residual=True,
            norm_layer=norm_layer,
        )
        self.stem = torch.nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        )
        self.residual_layers = resnet.residual_layers
        self.out_channels = 64 * 2 ** (len(layers) - 1)
        self.downsample_factor = 4 * 2 ** (len(layers) - 1)

    def forward(self, X: Tensor) -> Tensor:
        X = self.stem(X)
        for layer in self.residual_layers:
            X = layer(X)
        return X


class Upsample1D(torch.nn.Module):
    """
    Double the length with nearest-neighbor upsampling and a convolution,
    which avoids the checkerboard artifacts of transposed convolutions
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        norm_layer: NormLayer,
    ) -> None:
        super().__init__()
        self.up = torch.nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = torch.nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )
        self.norm = norm_layer(out_channels)
        self.act = torch.nn.ReLU(inplace=True)

    def forward(self, X: Tensor) -> Tensor:
        return self.act(self.norm(self.conv(self.up(X))))


class ResNet1DDecoder(torch.nn.Module):
    """
    Mirror of `ResNet1DEncoder`, which upsamples time by the same factor
    """

    def __init__(
        self,
        out_channels: int,
        layers: list[int],
        kernel_size: int,
        norm_layer: NormLayer,
    ) -> None:
        super().__init__()
        blocks = []
        width = 64 * 2 ** (len(layers) - 1)
        for i, num_blocks in enumerate(reversed(layers)):
            # undo the stride of each residual layer, which
            # all but the encoder's first layer have
            if i > 0:
                blocks.append(
                    Upsample1D(width, width // 2, kernel_size, norm_layer)
                )
                width //= 2
            blocks += [
                BasicBlock(width, width, kernel_size, norm_layer=norm_layer)
                for _ in range(num_blocks)
            ]
        # undo the encoder's max pooling and initial convolution
        blocks += [
            Upsample1D(width, width, kernel_size, norm_layer) for _ in range(2)
        ]
        self.blocks = torch.nn.Sequential(*blocks)
        self.head = torch.nn.Conv1d(
            width, out_channels, kernel_size=7, padding=3
        )

    def forward(self, X: Tensor) -> Tensor:
        return self.head(self.blocks(X))


class FSQAutoencoder(AutoencoderArchitecture):
    """
    Autoencoder that turns strain into discrete tokens with Finite Scalar
    Quantization (see `architectures.networks.FSQ`)

    Args:
        num_ifos:
            Number of interferometers
        sample_rate:
            Sample rate in Hz of the strain
        kernel_length:
            Length in seconds of the strain. Must be a whole number of tokens.
        levels:
            FSQ levels. The number of distinct tokens is their product.
        layers:
            Number of residual blocks in each layer of the encoder and, in
            reverse, of the decoder. Each token covers
            `4 * 2 ** (len(layers) - 1)` samples. Must have at least two
            layers, which `ResNet1D` requires.
        kernel_size:
            Kernel size of the convolutions. Must be odd.
        num_codebooks:
            Number of tokens for each stretch of time
        norm_layer:
            Normalization layer. The default, batch norm, uses fixed
            statistics at inference, so each token depends only on the strain
            near it and keeps the strain's amplitude. A norm over the time
            dimension, like `GroupNorm1D`, would do neither.
        per_ifo:
            Tokenize each interferometer on its own, with the same weights
            for all of them, rather than all of them together
    """

    def __init__(
        self,
        num_ifos: int,
        sample_rate: float,
        kernel_length: float,
        levels: list[int],
        layers: list[int],
        kernel_size: int = 7,
        num_codebooks: int = 1,
        norm_layer: NormLayer | None = None,
        per_ifo: bool = True,
    ) -> None:
        super().__init__()
        if len(layers) < 2:
            raise ValueError(f"layers must be at least 2 long, got {layers}")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        norm_layer = norm_layer or torch.nn.BatchNorm1d
        self.num_ifos = num_ifos
        self.per_ifo = per_ifo
        channels = 1 if per_ifo else num_ifos
        self.encoder = ResNet1DEncoder(
            channels, layers, kernel_size, norm_layer
        )
        self.quantizer = FSQ(self.encoder.out_channels, levels, num_codebooks)
        self.decoder = ResNet1DDecoder(
            channels, layers, kernel_size, norm_layer
        )

        size = int(sample_rate * kernel_length)
        if size % self.encoder.downsample_factor:
            raise ValueError(
                f"The kernel is {size} samples long, which must be divisible "
                f"by the {self.encoder.downsample_factor} samples per token"
            )

    def _split_ifos(self, X: Tensor) -> Tensor:
        return X.flatten(0, 1).unsqueeze(1) if self.per_ifo else X

    def _merge_ifos(self, X: Tensor) -> Tensor:
        """
        Merge the interferometers' outputs along the first dimension after
        the batch: channels for strain, and time for tokens
        """
        if not self.per_ifo:
            return X
        return X.unflatten(0, (-1, self.num_ifos)).flatten(1, 2)

    def encode(self, X: Tensor) -> torch.Tensor:
        """
        Tokenize strain of shape `(batch, num_ifos, time)`. If `per_ifo`, the
        tokens have shape `(batch, num_ifos * num_steps)`, with all of the
        first interferometer's tokens first. If not, their shape is
        `(batch, num_steps)`. More than one codebook adds a last dimension.
        """
        _, tokens = self.quantizer(self.encoder(self._split_ifos(X)))
        return self._merge_ifos(tokens)

    def decode(self, tokens: torch.Tensor) -> Tensor:
        """Reconstruct strain from the tokens that `encode` returns"""
        if self.per_ifo:
            tokens = tokens.unflatten(1, (self.num_ifos, -1)).flatten(0, 1)
        X = self.decoder(self.quantizer.decode(tokens))
        return self._merge_ifos(X)

    def forward(self, X: Tensor) -> tuple[Tensor, torch.Tensor]:
        """
        Returns the reconstructed strain, and its tokens as in `encode`
        """
        z, tokens = self.quantizer(self.encoder(self._split_ifos(X)))
        return self._merge_ifos(self.decoder(z)), self._merge_ifos(tokens)
