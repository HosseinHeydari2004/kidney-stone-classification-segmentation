"""Bounded file uploads; CPU/GPU work runs outside the async event loop."""
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from PIL import Image

from ..config import MAX_BYTES
from ..services.analysis_service import service
from ..services.model_registry import registry, ModelUnavailable
from ..utils import decode_image
from .schemas import Analysis, Classification, ClassificationCAM, Health, Segmentation, SegmentationCAM

router = APIRouter(prefix="/api")


async def image_from_upload(file: UploadFile) -> Image.Image:
    try:
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Maximum upload size is 12 MiB.")
        return await run_in_threadpool(decode_image, data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        await file.close()


async def execute(fn, *args):
    try:
        return await run_in_threadpool(fn, *args)
    except ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, "Model processing failed. Check server runtime and checkpoint compatibility.") from exc


@router.get("/health", response_model=Health)
async def health():
    return await run_in_threadpool(registry.health)


@router.post("/classification/predict", response_model=Classification)
async def classify(file: UploadFile = File(...)):
    return await execute(service.classify, await image_from_upload(file))


@router.post("/segmentation/predict", response_model=Segmentation)
async def segment(file: UploadFile = File(...)):
    return await execute(service.segment, await image_from_upload(file))


@router.post("/analyze", response_model=Analysis)
async def analyze(file: UploadFile = File(...)):
    image = await image_from_upload(file)
    return {"classification": await execute(service.classify, image),
            "segmentation": await execute(service.segment, image)}


@router.post("/explainability/classification", response_model=ClassificationCAM)
async def classification_cam(file: UploadFile = File(...), target_class: str | None = Form(None)):
    return await execute(service.classify, await image_from_upload(file), True, target_class)


@router.post("/explainability/segmentation", response_model=SegmentationCAM)
async def segmentation_cam(file: UploadFile = File(...)):
    return await execute(service.segment, await image_from_upload(file), True)
