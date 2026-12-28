import torch
from architectures.autoencoder import FSQAutoencoder
from architectures.pretraining import MaskedTokenTransformer
from torchmetrics import MeanMetric

from train.metrics import CodebookUsage
from train.model.base import AframeBase

Tensor = torch.Tensor

# A trained model only knows strain that was processed in the same way
PREPROCESSING_ARGS = (
    "ifos",
    "sample_rate",
    "kernel_length",
    "fduration",
    "asd_length",
    "fftlength",
    "highpass",
    "lowpass",
)


def load_checkpoint(path: str) -> tuple[dict[str, Tensor], dict]:
    """
    Loads the weights of the architecture and the arguments of the dataset
    from a checkpoint of an `AframeBase` model's training
    """
    # The checkpoint has pickled objects in its hyperparameters
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    prefix = "model."
    weights = {
        name.removeprefix(prefix): value
        for name, value in checkpoint["state_dict"].items()
        if name.startswith(prefix)
    }
    return weights, checkpoint["datamodule_hyper_parameters"]


def check_preprocessing(name: str, data_args: dict, trained_args: dict):
    """
    Raises an error if data isn't preprocessed in the way it was when the
    model called `name` was trained
    """
    for arg in PREPROCESSING_ARGS:
        ours, theirs = data_args[arg], trained_args[arg]
        if arg == "ifos":
            ours, theirs = list(ours), list(theirs)
        if ours != theirs:
            raise ValueError(
                f"The {name} was trained with {arg}={theirs}, but "
                f"the data has {arg}={ours}"
            )


def span_mask(
    batch_size: int,
    length: int,
    prob: float,
    span: int,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> Tensor:
    """
    Boolean mask of shape `(batch_size, length)` that is true in spans of
    `span` positions, which can overlap. Each position starts one with
    probability `prob`, and every sample has at least one.
    """
    starts = torch.rand(batch_size, length, device=device, generator=generator)
    starts = starts < prob
    starts[~starts.any(1), 0] = True
    # a position is masked if a span started at most `span - 1` before it
    starts = torch.nn.functional.pad(starts.float(), (span - 1, 0))
    mask = torch.nn.functional.max_pool1d(starts[:, None], span, stride=1)
    return mask[:, 0].bool()


class MaskedPretraining(AframeBase):
    """
    Trains a model to predict the tokens of the signal within noisy strain,
    part of which is hidden from it. The tokens come from a tokenizer that was
    trained with `FSQTokenizer`, and doesn't change.

    Meant to be trained on
    `train.data.pretraining.MaskedPretrainingAframeDataset`.

    Args:
        arch:
            Architecture to train
        tokenizer:
            Architecture of the tokenizer. Must have `per_ifo` set, and a
            single codebook.
        tokenizer_checkpoint:
            Path to the checkpoint of the tokenizer's training, such as the
            `best.ckpt` that it saves
        mask_prob:
            Probability that a position starts a masked span
        mask_span:
            Length of masked spans, in tokens
        visible_weight:
            Weight of the loss at positions that aren't masked, relative to
            the loss at the ones that are
        learning_rate, pct_lr_ramp, weight_decay:
            See `AframeBase`. Weight decay only applies to the weights of the
            transformer layers and of the output layer.
    """

    def __init__(
        self,
        arch: MaskedTokenTransformer,
        tokenizer: FSQAutoencoder,
        tokenizer_checkpoint: str,
        learning_rate: float,
        pct_lr_ramp: float,
        weight_decay: float = 0.0,
        mask_prob: float = 0.05,
        mask_span: int = 16,
        visible_weight: float = 4.0,
    ) -> None:
        super().__init__(
            arch,
            metric=MeanMetric(),
            learning_rate=learning_rate,
            pct_lr_ramp=pct_lr_ramp,
            weight_decay=weight_decay,
        )
        quantizer = tokenizer.quantizer
        if not tokenizer.per_ifo or quantizer.num_codebooks != 1:
            raise ValueError(
                "The tokenizer must have per_ifo set and a single codebook"
            )
        if quantizer.codebook_size != arch.num_tokens:
            raise ValueError(
                f"The tokenizer has {quantizer.codebook_size} tokens, but "
                f"the model predicts {arch.num_tokens}"
            )
        if tokenizer.encoder.downsample_factor != arch.samples_per_token:
            raise ValueError(
                f"The tokenizer has {tokenizer.encoder.downsample_factor} "
                "samples per token, but the model has "
                f"{arch.samples_per_token}"
            )

        weights, self.tokenizer_data_args = load_checkpoint(
            tokenizer_checkpoint
        )
        tokenizer.load_state_dict(weights)
        self.tokenizer = tokenizer.requires_grad_(False).eval()

        self.visible_loss = MeanMetric()
        self.noise_loss = MeanMetric()
        self.accuracy = MeanMetric()
        self.token_usage = CodebookUsage(arch.num_tokens)

    def setup(self, stage: str) -> None:
        check_preprocessing(
            "tokenizer",
            self.trainer.datamodule.hparams,
            self.tokenizer_data_args,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # the tokenizer's batch norms would update their statistics
        self.tokenizer.eval()
        return self

    def optimizer_params(self):
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            is_weight = (
                name.startswith(("blocks.", "head.")) and param.ndim > 1
            )
            (decay if is_weight else no_decay).append(param)
        return [
            {"params": decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def forward(
        self,
        X: Tensor,
        mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Returns the logits of the token at each position"""
        return self.model(X, mask, generator)

    @torch.no_grad()
    def tokenize(self, X: Tensor) -> Tensor:
        # in full precision, so that tokens don't depend on the trainer's
        with torch.autocast(X.device.type, enabled=False):
            return self.tokenizer.encode(X.float())

    def make_mask(
        self, X: Tensor, generator: torch.Generator | None = None
    ) -> Tensor:
        """Masks each interferometer's positions independently"""
        mask = span_mask(
            len(X) * self.model.num_ifos,
            self.model.num_steps,
            self.hparams.mask_prob,
            self.hparams.mask_span,
            X.device,
            generator,
        )
        return mask.view(len(X), -1)

    def token_losses(self, logits: Tensor, tokens: Tensor) -> Tensor:
        """Cross entropy at each position"""
        return torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), tokens, reduction="none"
        )

    def train_step(self, batch: tuple[Tensor, Tensor]) -> dict[str, Tensor]:
        X, signal = batch
        mask = self.make_mask(X)
        losses = self.token_losses(self(X, mask), self.tokenize(signal))
        visible = ~mask
        return {
            "train_masked_loss": (losses * mask).sum() / mask.sum(),
            "train_visible_loss": (losses * visible).sum()
            / visible.sum().clamp(min=1),
        }

    def compute_loss_fn(
        self, train_masked_loss: Tensor, train_visible_loss: Tensor
    ) -> Tensor:
        return (
            train_masked_loss
            + self.hparams.visible_weight * train_visible_loss
        )

    def on_validation_epoch_start(self) -> None:
        super().on_validation_epoch_start()
        # the token of silence, which most positions have
        silence = self.tokenize(
            torch.zeros(
                1,
                self.model.num_ifos,
                self.model.num_steps * self.model.samples_per_token,
                device=self.device,
            )
        )
        self.silence_token = silence.flatten().mode().values

    def validation_step(
        self, batch: tuple[int, Tensor, Tensor], batch_idx: int
    ) -> None:
        _, X_bg, X_inj = batch
        # hide the same positions, with the same noise, in every epoch
        generator = torch.Generator(X_bg.device).manual_seed(batch_idx)

        tokens = self.tokenize((X_inj - X_bg).flatten(0, 1))
        X = X_inj.flatten(0, 1).contiguous()
        mask = self.make_mask(X, generator)
        logits = self(X, mask, generator)
        losses = self.token_losses(logits, tokens)
        self.metric.update(losses[mask])
        self.visible_loss.update(losses[~mask])
        self.token_usage.update(tokens[mask])
        scored = mask & (tokens != self.silence_token)
        correct = logits.argmax(-1) == tokens
        self.accuracy.update(correct[scored].float())

        X = X_bg.contiguous()
        mask = self.make_mask(X, generator)
        losses = self.token_losses(
            self(X, mask, generator), self.tokenize(torch.zeros_like(X))
        )
        self.noise_loss.update(losses[mask])

        self.log("valid_loss", self.metric, prog_bar=True)
        self.log("valid_visible_loss", self.visible_loss)
        self.log("valid_noise_loss", self.noise_loss)
        self.log("valid_accuracy", self.accuracy)

    def on_validation_epoch_end(self) -> None:
        super().on_validation_epoch_end()
        # loss of always predicting the tokens' overall frequencies
        perplexity = self.token_usage.compute()["perplexity"]
        self.log("valid_baseline_loss", perplexity.log())
        self.token_usage.reset()
