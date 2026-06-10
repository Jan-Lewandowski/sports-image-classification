import io

from PIL import Image

from backend.app import create_app


class FakeModel:
    def __init__(self, available=True, error=None):
        self.available = available
        self.error = error

    def public_info(self):
        return {"key": "mobilenet_v3", "available": self.available}


class FakeRegistry:
    def __init__(self):
        self.models = {"mobilenet_v3": FakeModel()}

    def health(self):
        return {"status": "ok", "models": {"mobilenet_v3": {"available": True}}}

    def model_infos(self):
        return [{"key": "mobilenet_v3", "available": True}]

    def predict_all(self, _image):
        return {
            "primaryModel": "mobilenet_v3",
            "predictions": {
                "mobilenet_v3": {
                    "status": "success",
                    "predictedClass": "tennis",
                }
            },
            "totalTimeMs": 1.0,
        }


def image_file():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "green").save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_health():
    client = create_app(FakeRegistry()).test_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json["status"] == "ok"


def test_predict_requires_image():
    client = create_app(FakeRegistry()).test_client()
    response = client.post("/api/predict")
    assert response.status_code == 400


def test_predict_returns_all_model_result():
    client = create_app(FakeRegistry()).test_client()
    response = client.post(
        "/api/predict",
        data={"image": (image_file(), "sample.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.json["predictions"]["mobilenet_v3"]["predictedClass"] == "tennis"


def test_predict_rejects_invalid_file():
    client = create_app(FakeRegistry()).test_client()
    response = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"not an image"), "sample.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert response.json["error"] == "Plik nie jest poprawnym obrazem."
