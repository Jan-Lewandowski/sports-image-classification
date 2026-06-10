import base64
import io

import torch
from PIL import Image
from torch import nn

from backend.model_registry import create_grad_cam_overlay


class TinyCamModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(4, 2)

    def forward(self, inputs):
        features = self.features(inputs)
        return self.classifier(self.pool(features).flatten(1))


def test_grad_cam_returns_png_for_predicted_class():
    model = TinyCamModel().eval()
    image = Image.new("RGB", (20, 12), "green")
    tensor = torch.rand(3, 16, 16)

    result = create_grad_cam_overlay(model, tensor, image, image_size=16)

    prefix = "data:image/png;base64,"
    assert result["image"].startswith(prefix)
    decoded = Image.open(io.BytesIO(base64.b64decode(result["image"][len(prefix):])))
    assert decoded.size == (16, 16)
    assert result["class"] in (0, 1)
