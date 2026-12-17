"""FastAPI backend cho LAB 1 Computer Vision, sẵn sàng deploy trên Vercel."""

import base64
import sys
from pathlib import Path
from typing import Optional

import cv2
import PIL
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.image_ops import (
    convert_color_space,
    create_sample_image,
    crop_image,
    decode_image_bytes,
    draw_circle,
    draw_line,
    draw_rectangle,
    draw_text,
    encode_image_bytes,
    resize_image,
)

app = FastAPI(title="LAB 1 - Computer Vision API")

PUBLIC_DIR = ROOT_DIR / "public"
if PUBLIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(PUBLIC_DIR)), name="static")


def _parse_hex_bgr(hex_color: str) -> tuple[int, int, int]:
    """Chuyển mã màu #RRGGBB sang tuple (B, G, R) cho OpenCV."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0, 255, 0)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


@app.get("/")
async def serve_home():
    """Trả về trang giao diện web chính."""
    index_path = PUBLIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "API đang chạy. Không tìm thấy public/index.html."})
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health_check():
    """Kiểm tra trạng thái hệ thống và phiên bản thư viện."""
    return {
        "status": "ok",
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
    }


@app.post("/api/process")
async def process_image(
    file: Optional[UploadFile] = File(None),
    use_sample: bool = Form(False),
    operation: str = Form("original"),
    output_format: str = Form("png"),
    color_space: str = Form("GRAY"),
    x1: int = Form(50),
    y1: int = Form(50),
    x2: int = Form(350),
    y2: int = Form(280),
    resize_mode: str = Form("scale"),
    scale: float = Form(0.5),
    width: int = Form(320),
    height: int = Form(240),
    draw_shape: str = Form("rectangle"),
    draw_color: str = Form("#ef4444"),
    thickness: int = Form(3),
    text_content: str = Form("LAB 1 OpenCV"),
    font_scale: float = Form(1.0),
):
    """Xử lý ảnh theo từng bài tập trong LAB 1 và trả về ảnh base64 + thông số."""
    try:
        if file is not None and file.filename:
            raw_bytes = await file.read()
            img_bgr = decode_image_bytes(raw_bytes)
        elif use_sample:
            sample_path = Path("/tmp/lab1_sample.jpg")
            if not sample_path.exists():
                create_sample_image(sample_path)
            img_bgr = cv2.imread(str(sample_path))
        else:
            raise HTTPException(status_code=400, detail="Vui lòng tải ảnh lên hoặc chọn ảnh mẫu.")

        if operation == "original" or operation == "convert_format":
            result = img_bgr
        elif operation == "color_space":
            converted = convert_color_space(img_bgr, color_space)
            # Đưa RGB về BGR để encode PNG/JPG đúng màu hiển thị trên trình duyệt
            if color_space.upper() == "RGB":
                result = cv2.cvtColor(converted, cv2.COLOR_RGB2BGR)
            else:
                result = converted
        elif operation == "crop":
            result = crop_image(img_bgr, x1, y1, x2, y2)
        elif operation == "resize":
            if resize_mode == "scale":
                result = resize_image(img_bgr, scale=scale)
            else:
                result = resize_image(img_bgr, width=width, height=height)
        elif operation == "draw":
            bgr_color = _parse_hex_bgr(draw_color)
            if draw_shape == "line":
                result = draw_line(img_bgr, (x1, y1), (x2, y2), color_bgr=bgr_color, thickness=thickness)
            elif draw_shape == "circle":
                radius = max(10, abs(x2 - x1) // 2)
                result = draw_circle(img_bgr, (x1, y1), radius, color_bgr=bgr_color, thickness=thickness)
            elif draw_shape == "rectangle":
                result = draw_rectangle(img_bgr, (x1, y1), (x2, y2), color_bgr=bgr_color, thickness=thickness)
            elif draw_shape == "text":
                result = draw_text(
                    img_bgr,
                    text_content,
                    (x1, y1),
                    font_scale=font_scale,
                    color_bgr=bgr_color,
                    thickness=thickness,
                )
            else:
                raise HTTPException(status_code=400, detail=f"Hình vẽ không hợp lệ: {draw_shape}")
        else:
            raise HTTPException(status_code=400, detail=f"Thao tác không hợp lệ: {operation}")

        fmt = output_format.lower().lstrip(".")
        encoded = encode_image_bytes(result, fmt)
        mime = "jpeg" if fmt in ("jpg", "jpeg") else fmt
        b64 = base64.b64encode(encoded).decode("utf-8")

        h, w = result.shape[:2]
        channels = 1 if result.ndim == 2 else result.shape[2]
        return {
            "image_base64": f"data:image/{mime};base64,{b64}",
            "width": int(w),
            "height": int(h),
            "channels": int(channels),
            "format": fmt,
            "size_kb": round(len(encoded) / 1024, 2),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
