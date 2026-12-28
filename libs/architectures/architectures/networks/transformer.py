import torch
from torch import Tensor


class TransformerBlock(torch.nn.Module):
    """
    Transformer layer that normalizes the inputs of its attention and MLP
    ("pre-norm"). Every position can attend to every other one, unless
    `forward` is given a mask.

    Args:
        dim:
            Number of features of each position. Must be a multiple of
            `num_heads`.
        num_heads:
            Number of attention heads
        mlp_ratio:
            Size of the MLP's hidden layer relative to `dim`
        dropout:
            Dropout probability of the attention weights and of the outputs
            of the attention and MLP
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(
                f"dim must be a multiple of num_heads, got {dim} and "
                f"{num_heads}"
            )
        self.num_heads = num_heads
        self.dropout = dropout
        self.ln1 = torch.nn.LayerNorm(dim)
        self.qkv = torch.nn.Linear(dim, 3 * dim)
        self.proj = torch.nn.Linear(dim, dim)
        self.resid_drop = torch.nn.Dropout(dropout)
        self.ln2 = torch.nn.LayerNorm(dim)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(dim, mlp_ratio * dim),
            torch.nn.GELU(),
            torch.nn.Linear(mlp_ratio * dim, dim),
            torch.nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        """
        Args:
            x: Features of shape `(batch, positions, dim)`
            attn_mask:
                Boolean tensor of shape `(positions, positions)`, which is
                true where the first position may attend to the second
        """
        q, k, v = (
            t.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
            for t in self.qkv(self.ln1(x)).chunk(3, dim=-1)
        )
        attn = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).flatten(2)
        x = x + self.resid_drop(self.proj(attn))
        return x + self.mlp(self.ln2(x))
