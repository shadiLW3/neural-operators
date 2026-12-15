import torch

from neuralops.losses import relative_l2, relative_l2_per_sample
from neuralops.normalize import ScalarNormalizer


def test_relative_l2_is_zero_for_exact_prediction() -> None:
    y = torch.randn(4, 1, 16)
    assert relative_l2(y, y).item() == 0.0


def test_relative_l2_is_scale_invariant() -> None:
    torch.manual_seed(0)
    y = torch.randn(3, 1, 8, 8)
    pred = y + 0.1 * torch.randn_like(y)
    torch.testing.assert_close(relative_l2(pred, y), relative_l2(10 * pred, 10 * y))


def test_relative_l2_per_sample_value() -> None:
    y = torch.tensor([[[3.0, 4.0]]])
    pred = torch.tensor([[[3.0, 3.0]]])
    torch.testing.assert_close(relative_l2_per_sample(pred, y), torch.tensor([0.2]))


def test_normalizer_round_trip() -> None:
    x = torch.randn(10, 1, 32) * 5 + 2
    norm = ScalarNormalizer.fit(x)
    torch.testing.assert_close(norm.decode(norm.encode(x)), x)
    assert abs(norm.encode(x).mean().item()) < 1e-5
