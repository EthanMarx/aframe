import pytest
import torch
from train import matmul_conv
from train.matmul_conv import MatmulConv1d


@pytest.mark.parametrize("max_rows", [2**18, 100])
@pytest.mark.parametrize(
    "kernel_size, stride, padding",
    [(3, 1, 1), (3, 2, 1), (1, 2, 0), (7, 2, 3)],
)
def test_matmul_conv(monkeypatch, max_rows, kernel, stride, pad):
    monkeypatch.setattr(matmul_conv, "MAX_ROWS", max_rows)
    conv = torch.nn.Conv1d(4, 8, kernel, stride, pad, dtype=torch.float64)
    x = torch.randn(5, 4, 129, dtype=torch.float64, requires_grad=True)
    outputs = []
    for cls in [torch.nn.Conv1d, MatmulConv1d]:
        conv.__class__ = cls
        y = conv(x)
        grads = torch.autograd.grad(y.sin().sum(), [x, *conv.parameters()])
        outputs.append([y, *grads])
    for expected, actual in zip(*outputs, strict=True):
        torch.testing.assert_close(actual, expected)
