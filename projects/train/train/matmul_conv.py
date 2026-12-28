import torch
from lightning.pytorch.callbacks import Callback

# On some AMD GPUs, single precision products of matrices with more than 2^19
# rows are silently wrong, so larger inputs are split up
MAX_ROWS = 2**18


class MatmulConv1d(torch.nn.Conv1d):
    """
    `torch.nn.Conv1d` computed as a matrix product, with the same parameters
    and output. This is a lot faster on AMD GPUs, whose convolution kernels
    are slow for 1D data, in particular with half precision.
    """

    @staticmethod
    def supports(conv: torch.nn.Conv1d) -> bool:
        return (
            conv.groups == 1
            and conv.dilation == (1,)
            and conv.padding_mode == "zeros"
            and not isinstance(conv.padding, str)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.padding[0]
        x = torch.nn.functional.pad(x, (pad, pad))
        x = x.unfold(-1, self.kernel_size[0], self.stride[0])
        batch, _, length, _ = x.shape
        # (batch * length, in_channels * kernel_size)
        x = x.transpose(1, 2).flatten(0, 1).flatten(1)
        weight = self.weight.flatten(1)
        x = torch.cat(
            [
                torch.nn.functional.linear(chunk, weight, self.bias)
                for chunk in x.split(MAX_ROWS)
            ]
        )
        return x.view(batch, length, -1).transpose(1, 2)


class MatmulConvs(Callback):
    """
    Compute the model's 1D convolutions as matrix products during training.
    Checkpoints and the exported model aren't affected.
    """

    def on_fit_start(self, trainer, pl_module):
        self.convs = [
            module
            for module in pl_module.modules()
            if type(module) is torch.nn.Conv1d
            and MatmulConv1d.supports(module)
        ]
        for conv in self.convs:
            conv.__class__ = MatmulConv1d

    def on_train_end(self, trainer, pl_module):
        # Lightning runs checkpoint callbacks last, so this is
        # before `ModelCheckpoint` exports the model
        for conv in self.convs:
            conv.__class__ = torch.nn.Conv1d
