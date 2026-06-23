"""Smoke test - confirms the Attention U-Net produces correctly-shaped output."""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.architectures.attention_unet import AttentionUNet


def test_output_shape():
    model = AttentionUNet()
    dummy = torch.randn(1, 3, 256, 256)
    output = model(dummy)
    assert output.shape == (1, 1, 256, 256)


if __name__ == "__main__":
    test_output_shape()
    print("test_output_shape passed")
