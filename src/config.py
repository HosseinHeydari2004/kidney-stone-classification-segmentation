"""Runtime configuration. Paths are relative to the project root by default."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(ROOT / "models")))
CLASSIFIER_PATH = Path(os.getenv("CLASSIFIER_PATH", str(MODEL_DIR / "best_model_final.pt")))
SEGMENTER_PATH = Path(os.getenv("SEGMENTER_PATH", str(MODEL_DIR / "best_modified_unet_kssd2025.pth")))
SEG_THRESHOLD = float(os.getenv("SEG_THRESHOLD", "0.10"))
if not 0 < SEG_THRESHOLD < 1:
    raise ValueError("SEG_THRESHOLD must be strictly between zero and one")
THRESHOLD_SOURCE = (
    "Segmentation notebook cell 16 and technical report §8.1: validation-selected 0.10"
    if SEG_THRESHOLD == 0.10 else "Operator configuration override; not recalibrated by application"
)
SIZE = (512, 512)
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 4_194_304
DISCLAIMER = "Research and educational use only. AI results are not a clinical diagnosis. Scores are not necessarily calibrated probabilities."
CAM_NOTE = "Grad-CAM visualizes regions that influence the model's prediction. It is an exploratory interpretability aid, not a clinical explanation or diagnostic confirmation."
