"""Lightweight smoke test that does not need project data or network access."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import ImprovedGRUModel


def main():
    torch.manual_seed(0)
    model = ImprovedGRUModel(input_dim=3, hidden_dim=8, num_layers=2, output_dim=1)
    x = torch.randn(2, 5, 3)
    y = model(x)
    assert tuple(y.shape) == (2, 1), tuple(y.shape)
    print("smoke_test: model forward pass OK")


if __name__ == "__main__":
    main()
