"""Test a deliberate 5x5 pooling choice with a full batch and a tail batch."""
import torch
from torch import nn


def main():
    head = nn.Linear(800, 300)
    pool = nn.AdaptiveAvgPool2d((5, 5))
    with torch.no_grad():
        for batch in (32, 1):
            features = torch.zeros(batch, 32, 61, 61)
            raw = features.flatten(1)
            assert raw.shape[1] == 119072 and raw.shape[1] != head.in_features
            pooled = pool(features).flatten(1)
            assert pooled.shape == (batch, head.in_features)
            result = head(pooled)
            print(f"batch={batch}  raw={raw.shape[1]}  pooled={pooled.shape[1]}  output={tuple(result.shape)}")
            assert result.shape == (batch, 300)


if __name__ == "__main__":
    main()
