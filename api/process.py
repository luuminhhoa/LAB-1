"""Endpoint /api/process cho Vercel và local FastAPI."""

import base64
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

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

app = FastAPI()


def _parse_hex_bgr(hex_color: str) -> tuple[int, int, int]:
    """Chuyển mã màu #RRGGBB sang tuple (B, G, R) cho OpenCV."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0, 255, 0)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


@app.post("/")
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
    annotations: Optional[str] = Form(None),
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

        if operation in ("original", "convert_format"):
            result = img_bgr
        elif operation == "color_space":
            converted = convert_color_space(img_bgr, color_space)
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
            if annotations:
                items = json.loads(annotations)
                result = img_bgr.copy()
                for item in items:
                    shape = item.get("type")
                    bgr = _parse_hex_bgr(item.get("color", "#ef4444"))
                    thick = int(item.get("thickness", 3))
                    ix1, iy1 = int(item.get("x1", 0)), int(item.get("y1", 0))
                    ix2, iy2 = int(item.get("x2", 0)), int(item.get("y2", 0))
                    if shape == "line":
                        result = draw_line(result, (ix1, iy1), (ix2, iy2), color_bgr=bgr, thickness=thick)
                    elif shape == "circle":
                        radius = max(5, int(item.get("radius", 30)))
                        result = draw_circle(result, (ix1, iy1), radius, color_bgr=bgr, thickness=thick)
                    elif shape == "rectangle":
                        result = draw_rectangle(result, (ix1, iy1), (ix2, iy2), color_bgr=bgr, thickness=thick)
                    elif shape == "text":
                        result = draw_text(
                            result,
                            item.get("text", "Text"),
                            (ix1, iy1),
                            font_scale=float(item.get("fontScale", 1.0)),
                            color_bgr=bgr,
                            thickness=thick,
                        )
            else:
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
