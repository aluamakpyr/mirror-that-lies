"""Build tiny TorchScript stand-ins so CI can test the API without the trained weights.

Usage: python scripts/make_dummy_models.py models_dir
"""
import json
import sys
from pathlib import Path

import torch
from torch import nn


class DummyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4, 1)

    def forward(self, x):
        h = torch.relu(self.conv(x)).mean(dim=(2, 3))
        return self.fc(h).view(-1)


class DummyGenerator(nn.Module):
    def __init__(self, z_dim=128, size=64):
        super().__init__()
        self.size = size
        self.fc = nn.Linear(z_dim, 3 * size * size)

    def forward(self, z):
        return torch.tanh(self.fc(z)).view(-1, 3, self.size, self.size)


def build(out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    det = torch.jit.trace(DummyDetector().eval(), torch.randn(1, 3, 64, 64))
    gen = torch.jit.trace(DummyGenerator().eval(), torch.randn(1, 128))
    det.save(str(out / "detector.pt"))
    gen.save(str(out / "generator.pt"))
    meta = {"version": "dummy-0", "threshold": 0.5, "z_dim": 128, "img_size": 64}
    (out / "metadata.json").write_text(json.dumps(meta))
    return out


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "models"))
