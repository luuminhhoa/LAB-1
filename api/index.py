"""FastAPI app tổng hợp cho chạy local (uvicorn api.index:app --reload)."""

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.health import health_check
from api.process import process_image

app = FastAPI(title="LAB 1 - Computer Vision API")

PUBLIC_DIR = ROOT_DIR / "public"
if PUBLIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(PUBLIC_DIR)), name="static")


@app.get("/")
async def serve_home():
    """Trả về trang giao diện web chính."""
    index_path = PUBLIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "API đang chạy. Không tìm thấy public/index.html."})
    return FileResponse(str(index_path))


app.add_api_route("/api/health", health_check, methods=["GET"])
app.add_api_route("/api/process", process_image, methods=["POST"])
