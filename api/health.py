"""Endpoint /api/health cho Vercel và local FastAPI."""

import sys
from pathlib import Path

import cv2
import PIL
from fastapi import FastAPI

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

app = FastAPI()


@app.get("/")
@app.get("/api/health")
async def health_check():
    """Kiểm tra trạng thái hệ thống và phiên bản thư viện."""
    return {
        "status": "ok",
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
    }
