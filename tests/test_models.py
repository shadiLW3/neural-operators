import math

import pytest
import torch

from neuralops.models import FNO1d, FNO2d, SpectralConv1d, SpectralConv2d, UNet, count_parameters
from neuralops.models.factory import build_model
from neuralops.models.fno import _padding


def _bandlimited_1d(n: int) -> torch.Tensor:
    x = torch.arange(n, dtype=torch.float64) / n
    signal = torch.sin(2 * math.pi * x) + 0.5 * torch.cos(6 * math.pi * x)
    return signal.expand(2, 3, n).clone()


def test_spectral_conv1d_is_discretization_invariant() -> None:
    torch.manual_seed(0)
    layer = SpectralConv1d(3, 4, modes=8)
    layer.weight.data = layer.weight.data.to(torch.complex128)
    coarse = layer(_bandlimited_1d(32))
    fine = layer(_bandlimited_1d(64))
    torch.testing.assert_close(coarse, fine[..., ::2], atol=1e-10, rtol=1e-8)


def test_spectral_conv2d_is_discretization_invariant() -> None:
    torch.manual_seed(0)
    layer = SpectralConv2d(2, 2, modes1=4, modes2=4)
    layer.weight_pos.data = layer.weight_pos.data.to(torch.complex128)
    layer.weight_neg.data = layer.weight_neg.data.to(torch.complex128)

    def field(n: int) -> torch.Tensor:
        x = torch.arange(n, dtype=torch.float64) / n
        gx, gy = torch.meshgrid(x, x, indexing="ij")
        f = torch.sin(2 * math.pi * gx) * torch.cos(4 * math.pi * gy) + torch.cos(2 * math.pi * gy)
        return f.expand(1, 2, n, n).clone()

    coarse = layer(field(16))
    fine = layer(field(32))
    torch.testing.assert_close(coarse, fine[..., ::2, ::2], atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("n", [32, 64, 100])
def test_fno1d_runs_at_any_resolution(n: int) -> None:
    model = FNO1d(modes=8, width=8, num_layers=2)
    assert model(torch.randn(2, 1, n)).shape == (2, 1, n)


@pytest.mark.parametrize("s", [11, 22, 43])
def test_fno2d_runs_at_any_resolution(s: int) -> None:
    model = FNO2d(modes1=4, modes2=4, width=8, num_layers=2, padding_fraction=0.1)
    assert model(torch.randn(2, 1, s, s)).shape == (2, 1, s, s)


@pytest.mark.parametrize("dim,shape", [(1, (2, 1, 50)), (2, (2, 1, 21, 21))])
def test_unet_preserves_shape(dim: int, shape: tuple[int, ...]) -> None:
    model = UNet(dim=dim, base_width=4, depth=2)
    assert model(torch.randn(*shape)).shape == shape


def test_padding_lands_on_fft_friendly_size() -> None:
    for n in (22, 43, 85, 128):
        padded = n + _padding(n, 0.1)
        assert padded >= n * 1.1
        while padded % 2 == 0:
            padded //= 2
        while padded % 3 == 0:
            padded //= 3
        while padded % 5 == 0:
            padded //= 5
        assert padded == 1
    assert _padding(64, 0.0) == 0


def test_count_parameters_counts_complex_as_two() -> None:
    layer = SpectralConv1d(2, 3, modes=5)
    assert count_parameters(layer) == 2 * 2 * 3 * 5


def test_build_model_rejects_unknown_name() -> None:
    with pytest.raises(ValueError):
        build_model("transformer", 1)
