import torch
from architectures.supervised import SupervisedArchitecture

from train.model.pretraining import check_preprocessing, load_checkpoint
from train.model.supervised import SupervisedAframe

Tensor = torch.Tensor

# Weights that are only needed in pretraining: the output layer, and what the
# transformer sees at masked positions
PRETRAINING_WEIGHTS = ("head.", "mask_emb")


class PretrainedAframe(SupervisedAframe):
    """
    Trains a classifier that starts from the weights of a pretrained model,
    such as an `architectures.pretraining.SupervisedTokenTransformer` from
    pretraining with `MaskedPretraining`.

    Args:
        arch:
            Architecture to train. Its output layer must be called `head`,
            and is the only part that doesn't come from pretraining.
        pretrained_checkpoint:
            Path to the checkpoint of the pretraining, such as the `best.ckpt`
            that it saves. If `None`, all of the weights start out random,
            which shows what pretraining is worth.
        pretrained_lr_scale:
            Learning rate of the pretrained weights, relative to that of the
            output layer. Not used without a `pretrained_checkpoint`.
        *args, **kwargs:
            See `AframeBase`
    """

    def __init__(
        self,
        arch: SupervisedArchitecture,
        *args,
        pretrained_checkpoint: str | None,
        pretrained_lr_scale: float = 0.3,
        **kwargs,
    ) -> None:
        super().__init__(arch, *args, **kwargs)
        self.pretrained_data_args = None
        if pretrained_checkpoint is not None:
            weights, self.pretrained_data_args = load_checkpoint(
                pretrained_checkpoint
            )
            self.load_pretrained(weights)

    def load_pretrained(self, weights: dict[str, Tensor]) -> None:
        """
        Load all of the architecture's weights except for the output layer's.
        The others must be exactly those of the pretrained model, so that
        none of its layers go missing unnoticed.
        """
        weights = {
            name: value
            for name, value in weights.items()
            if not name.startswith(PRETRAINING_WEIGHTS)
        }
        head = {
            name: value
            for name, value in self.model.state_dict().items()
            if name.startswith("head.")
        }
        self.model.load_state_dict({**weights, **head})

    def setup(self, stage: str) -> None:
        if self.pretrained_data_args is not None:
            check_preprocessing(
                "pretrained model",
                self.trainer.datamodule.hparams,
                self.pretrained_data_args,
            )

    def optimizer_params(self):
        head, pretrained = [], []
        for name, param in self.model.named_parameters():
            (head if name.startswith("head.") else pretrained).append(param)
        scale = 1.0
        if self.pretrained_data_args is not None:
            scale = self.hparams.pretrained_lr_scale
        return [
            {"params": head},
            {"params": pretrained, "lr_scale": scale},
        ]
