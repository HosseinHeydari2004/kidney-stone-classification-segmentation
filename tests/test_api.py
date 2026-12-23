from io import BytesIO
from threading import RLock
from PIL import Image
import torch
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api import routes
from src.services.model_registry import Registry
from src.services.analysis_service import AnalysisService
from test_pipeline import META
from test_grad_cam import TinyClassifier, TinySegmenter

torch.set_num_threads(2)
client = TestClient(app)


def image_file():
    buffer = BytesIO()
    Image.new("L", (96,64), 100).save(buffer, format="PNG")
    return {"file": ("sample.png", buffer.getvalue(), "image/png")}


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200 and response.json()["threshold"] == .1
    assert response.headers["Cache-Control"] == "no-store"


def test_invalid_and_missing_upload():
    assert client.post("/api/classification/predict").status_code == 422
    assert client.post("/api/classification/predict",files={"file":("x.png",b"bad","image/png")}).status_code == 400
    assert client.post("/api/segmentation/predict",files={"file":("x.png",b"x"*(12*1024*1024+1),"image/png")}).status_code == 413


def test_missing_checkpoint(monkeypatch,tmp_path):
    registry = Registry()
    registry.paths["classification"] = tmp_path / "nonexistent.pt"
    monkeypatch.setattr(routes, "service", AnalysisService(registry))
    assert client.post("/api/classification/predict",files=image_file()).status_code == 503


@pytest.fixture
def isolated_service(monkeypatch):
    cls = TinyClassifier().eval()
    cls.layer4 = torch.nn.Sequential(torch.nn.Identity(),torch.nn.Identity(),cls.features[3])
    seg = TinySegmenter().eval()
    class UnitRegistry:
        lock=RLock()
        def get(self,kind):
            return (cls,META,torch.device("cpu")) if kind=="classification" else (seg,{"arch":"ModifiedUNet"},torch.device("cpu"))
    monkeypatch.setattr(routes,"service",AnalysisService(UnitRegistry()))


@pytest.mark.parametrize("endpoint,fields", [
    ("/classification/predict",["probabilities","predicted_class"]),
    ("/segmentation/predict",["mask","regions","threshold"]),
    ("/analyze",["classification","segmentation"]),
    ("/explainability/classification",["heatmap","cam_overlay","target_layer"]),
    ("/explainability/segmentation",["heatmap","used_fallback","selected_pixels"]),
])
def test_api_isolated_models(isolated_service,endpoint,fields):
    response=client.post("/api"+endpoint,files=image_file())
    assert response.status_code==200, response.text[:300]
    assert all(k in response.json() for k in fields)


def test_invalid_cam_target(isolated_service):
    response=client.post("/api/explainability/classification",files=image_file(),data={"target_class":"invalid"})
    assert response.status_code==422
