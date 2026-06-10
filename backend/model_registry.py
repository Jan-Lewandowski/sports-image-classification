import base64
import io
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as functional
from dotenv import load_dotenv
from PIL import Image
from matplotlib import colormaps

from src.models import (
    SimpleCNN,
    SimpleMLP,
    count_parameters,
    create_mobilenet_v3_transfer,
    create_resnet18_transfer,
)
from src.transforms import create_transforms


ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / "backend/.env")


MODEL_CONFIGS = {
    "mobilenet_v3": {
        "display_name": "MobileNetV3",
        "description": "Główny model transfer learning, wybrany na podstawie walidacji.",
        "checkpoint": "outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/model.pt",
        "metrics": "outputs/final_test/mobilenet_v3_after/metrics.json",
        "metric_split": "test",
        "primary": True,
    },
    "resnet18": {
        "display_name": "ResNet18",
        "description": "Większy model transfer learning wykorzystywany do porównania.",
        "checkpoint": "outputs/before_preprocessing/20260609_194317_838716_resnet18/model.pt",
        "metrics": "outputs/before_preprocessing/20260609_194317_838716_resnet18/metrics.json",
        "metric_split": "valid",
        "primary": False,
    },
    "cnn": {
        "display_name": "Prosty CNN",
        "description": "Sieć konwolucyjna uczona od początku na obrazach 64x64.",
        "checkpoint": "outputs/after_preprocessing/20260609_200634_426559_cnn/model.pt",
        "metrics": "outputs/after_preprocessing/20260609_200634_426559_cnn/metrics.json",
        "metric_split": "valid",
        "primary": False,
    },
    "mlp": {
        "display_name": "MLP",
        "description": "Sieć neuronowa działająca na spłaszczonych obrazach 64x64.",
        "checkpoint": "outputs/before_preprocessing/20260609_195818_093677_mlp/model.pt",
        "metrics": "outputs/before_preprocessing/20260609_195818_093677_mlp/metrics.json",
        "metric_split": "valid",
        "primary": False,
    },
    "knn": {
        "display_name": "kNN",
        "description": "Klasyfikator bazowy porównujący spłaszczone obrazy 64x64.",
        "checkpoint": "backend/artifacts/knn_before.joblib",
        "metrics": "outputs/before_preprocessing/20260609_195635_575611_knn/metrics.json",
        "metric_split": "valid",
        "primary": False,
        "image_size": 64,
        "preprocessing": "before",
    },
}


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def create_neural_model(checkpoint):
    model_name = checkpoint["model_name"]
    classes = checkpoint["classes"]
    dropout = checkpoint.get("dropout", 0.3)

    if model_name == "mobilenet_v3":
        return create_mobilenet_v3_transfer(
            num_classes=len(classes),
            dropout=dropout,
            pretrained=False,
        )
    if model_name == "resnet18":
        return create_resnet18_transfer(
            num_classes=len(classes),
            dropout=dropout,
            pretrained=False,
        )
    if model_name == "cnn":
        return SimpleCNN(dropout=dropout, num_classes=len(classes))
    if model_name == "mlp":
        return SimpleMLP(
            image_size=checkpoint["image_size"],
            dropout=dropout,
            num_classes=len(classes),
        )
    raise ValueError(f"Unsupported neural model: {model_name}")


def format_top_predictions(classes, probabilities, top_k=3):
    top_indices = np.argsort(probabilities)[::-1][:top_k]
    return [
        {
            "class": classes[index],
            "probability": float(probabilities[index]),
        }
        for index in top_indices
    ]


def create_grad_cam_overlay(model, tensor, image, image_size):
    activations = []
    gradients = []
    target_layer = model.features[-1]

    forward_handle = target_layer.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output)
    )
    backward_handle = target_layer.register_full_backward_hook(
        lambda _module, _grad_inputs, grad_outputs: gradients.append(grad_outputs[0])
    )

    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor.unsqueeze(0))
        predicted_index = int(logits.argmax(dim=1).item())
        logits[0, predicted_index].backward()

        weights = gradients[0].mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * activations[0]).sum(dim=1, keepdim=True))
        heatmap = functional.interpolate(
            heatmap,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        heatmap -= heatmap.min()
        maximum = heatmap.max()
        if maximum > 0:
            heatmap /= maximum

        heatmap_array = heatmap.detach().cpu().numpy()
        rgba = colormaps["inferno"](heatmap_array, bytes=True)
        rgba[:, :, 3] = (heatmap_array * 190).astype(np.uint8)
        overlay = Image.fromarray(rgba)
        resized_image = image.convert("RGB").resize(
            (image_size, image_size),
            Image.Resampling.BILINEAR,
        ).convert("RGBA")
        composite = Image.alpha_composite(resized_image, overlay).convert("RGB")
        buffer = io.BytesIO()
        composite.save(buffer, format="PNG")
        return {
            "class": predicted_index,
            "image": f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}",
        }
    finally:
        forward_handle.remove()
        backward_handle.remove()


@dataclass
class LoadedModel:
    key: str
    display_name: str
    description: str
    primary: bool
    metric_split: str
    metrics: dict
    model: object = None
    classes: list = None
    image_size: int = None
    preprocessing: str = None
    transform: object = None
    parameters: int = 0
    error: str = None
    inference_lock: object = field(default_factory=threading.Lock, repr=False)

    @property
    def available(self):
        return self.model is not None and self.error is None

    def public_info(self):
        accuracy = self.metrics.get("test_accuracy", self.metrics.get("eval_accuracy"))
        macro_f1 = self.metrics.get("test_macro_f1", self.metrics.get("eval_macro_f1"))
        return {
            "key": self.key,
            "displayName": self.display_name,
            "description": self.description,
            "primary": self.primary,
            "available": self.available,
            "error": self.error,
            "metricSplit": self.metric_split,
            "accuracy": accuracy,
            "macroF1": macro_f1,
            "imageSize": self.image_size,
            "preprocessing": self.preprocessing,
            "parameters": self.parameters,
        }

    def predict(self, image):
        if not self.available:
            raise RuntimeError(self.error or "Model is unavailable.")
        with self.inference_lock:
            return self._predict(image)

    def _predict(self, image):
        start_time = time.perf_counter()
        rgb_image = image.convert("RGB")
        tensor = self.transform(rgb_image)

        if self.key == "knn":
            probabilities = self.model.predict_proba(
                tensor.reshape(1, -1).numpy()
            )[0]
            model_classes = self.model.classes_.astype(int)
            full_probabilities = np.zeros(len(self.classes), dtype=float)
            full_probabilities[model_classes] = probabilities
            probabilities = full_probabilities
        elif self.key == "mobilenet_v3":
            grad_cam = create_grad_cam_overlay(
                self.model,
                tensor,
                rgb_image,
                self.image_size,
            )
            with torch.no_grad():
                logits = self.model(tensor.unsqueeze(0))
                probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        else:
            with torch.no_grad():
                logits = self.model(tensor.unsqueeze(0))
                probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_predictions = format_top_predictions(self.classes, probabilities)
        result = {
            "status": "success",
            "predictedClass": top_predictions[0]["class"],
            "confidence": top_predictions[0]["probability"],
            "topPredictions": top_predictions,
            "inferenceTimeMs": round((time.perf_counter() - start_time) * 1000, 2),
        }
        if self.key == "mobilenet_v3":
            result["gradCam"] = {
                "targetClass": self.classes[grad_cam["class"]],
                "overlay": grad_cam["image"],
            }
        return result


class ModelRegistry:
    def __init__(self, device=None):
        self.device = device or os.getenv("MODEL_DEVICE", "cpu")
        if self.device != "cpu":
            raise ValueError("The web API currently supports CPU inference only.")
        self.models = {}
        self._load_models()

    def _load_models(self):
        for key, config in MODEL_CONFIGS.items():
            loaded = LoadedModel(
                key=key,
                display_name=config["display_name"],
                description=config["description"],
                primary=config["primary"],
                metric_split=config["metric_split"],
                metrics={},
            )
            try:
                metrics_path = resolve_path(
                    os.getenv(f"{key.upper()}_METRICS_PATH", config["metrics"])
                )
                loaded.metrics = load_json(metrics_path)
                checkpoint_path = resolve_path(
                    os.getenv(f"{key.upper()}_CHECKPOINT_PATH", config["checkpoint"])
                )

                if key == "knn":
                    artifact = joblib.load(checkpoint_path)
                    loaded.model = artifact["model"]
                    loaded.classes = artifact["classes"]
                    loaded.image_size = artifact["image_size"]
                    loaded.preprocessing = artifact["preprocessing"]
                    _, loaded.transform = create_transforms(
                        loaded.image_size,
                        loaded.preprocessing,
                    )
                else:
                    checkpoint = torch.load(
                        checkpoint_path,
                        map_location="cpu",
                        weights_only=False,
                    )
                    loaded.model = create_neural_model(checkpoint)
                    loaded.model.load_state_dict(checkpoint["model_state_dict"])
                    loaded.model.eval()
                    loaded.classes = checkpoint["classes"]
                    loaded.image_size = checkpoint["image_size"]
                    loaded.preprocessing = checkpoint["preprocessing"]
                    loaded.parameters = count_parameters(loaded.model)
                    _, loaded.transform = create_transforms(
                        checkpoint["image_size"],
                        checkpoint["preprocessing"],
                        checkpoint.get("grayscale", False),
                    )
            except Exception as error:
                loaded.error = str(error)
            self.models[key] = loaded

    def health(self):
        return {
            "status": "ok" if any(model.available for model in self.models.values()) else "error",
            "models": {
                key: {
                    "available": model.available,
                    "error": model.error,
                }
                for key, model in self.models.items()
            },
        }

    def model_infos(self):
        return sorted(
            (model.public_info() for model in self.models.values()),
            key=lambda model: model["macroF1"] or 0,
            reverse=True,
        )

    def predict_all(self, image):
        start_time = time.perf_counter()
        predictions = {}
        for key, model in self.models.items():
            try:
                predictions[key] = model.predict(image)
            except Exception as error:
                predictions[key] = {
                    "status": "error",
                    "error": str(error),
                }
        return {
            "primaryModel": "mobilenet_v3",
            "predictions": predictions,
            "totalTimeMs": round((time.perf_counter() - start_time) * 1000, 2),
        }
