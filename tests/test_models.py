"""PyTorch smoke test: every variant runs forward + backward with the right shapes.
Run:  python -m tests.test_models
"""
import numpy as np
import torch

from src.config import MODEL_VARIANTS
from src.models import SegNet, count_params
from src.train import SliceDataset, dice_ce_loss, region_dice


def main():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 128, 128)
    y = torch.randint(0, 4, (2, 128, 128))
    for name, flags in MODEL_VARIANTS.items():
        model = SegNet(**flags)
        out = model(x)
        assert out.shape == (2, 4, 128, 128), (name, out.shape)
        loss = dice_ce_loss(out, y)
        loss.backward()
        assert torch.isfinite(loss)
        print(f"{name:12s} params {count_params(model) / 1e6:6.2f} M   loss {loss.item():.3f}")
    ds = SliceDataset(np.random.randn(3, 4, 128, 128).astype(np.float16),
                      np.random.randint(0, 4, (3, 128, 128)).astype(np.uint8), augment=True)
    xb, yb = ds[0]
    assert xb.shape == (4, 128, 128) and yb.dtype == torch.int64
    d = region_dice(yb[None], yb[None])
    assert all(abs(v - 1) < 1e-9 for v in d.values())
    print("MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
