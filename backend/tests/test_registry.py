from backend.model_registry import ModelRegistry


class SuccessfulModel:
    def predict(self, _image):
        return {"status": "success", "predictedClass": "tennis"}


class FailingModel:
    def predict(self, _image):
        raise RuntimeError("Model unavailable")


def test_prediction_continues_when_one_model_fails():
    registry = ModelRegistry.__new__(ModelRegistry)
    registry.models = {
        "mobilenet_v3": SuccessfulModel(),
        "knn": FailingModel(),
    }

    result = registry.predict_all(object())

    assert result["predictions"]["mobilenet_v3"]["status"] == "success"
    assert result["predictions"]["knn"]["status"] == "error"
    assert result["predictions"]["knn"]["error"] == "Model unavailable"
