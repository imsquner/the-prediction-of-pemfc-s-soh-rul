"""Run CPU forward passes with synthetic inputs, without loading any artifacts."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import ImprovedGRUModel


@torch.inference_mode()
def check_forward(model, inputs):
    output = model.eval()(inputs)
    name = type(model).__name__
    if tuple(output.shape) != (inputs.size(0), 1):
        raise AssertionError(f"{name} unexpected output shape {tuple(output.shape)}")
    if not torch.isfinite(output).all().item():
        raise AssertionError(f"{name} output contains NaN or infinity")
    print(f"smoke_test: {name} forward pass OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-training-model",
        action="store_true",
        help="Also check train.PEMFCGRUModel (requires requirements.txt).",
    )
    args = parser.parse_args()
    torch.manual_seed(0)
    model = ImprovedGRUModel(input_dim=3, hidden_dim=8, num_layers=2, output_dim=1)
    check_forward(model, torch.randn(2, 5, 3))

    if args.include_training_model:
        from train import ModelConfig, PEMFCGRUModel

        # ModelConfig creates output directories during initialization.
        with TemporaryDirectory() as directory:
            config = ModelConfig(
                device="cpu",
                save_dir=directory,
                gru_hidden_size=8,
                gru_num_layers=2,
                bidirectional=False,
            )
            model = PEMFCGRUModel(config, input_size=5)
            check_forward(model, torch.randn(2, config.sequence_length, 5))


if __name__ == "__main__":
    main()
