"""Các hàm xử lý ảnh cơ bản bằng OpenCV và Pillow cho LAB 1."""

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image


def create_sample_image(output_path: Union[str, Path], width: int = 640, height: int = 420) -> Path:
    """Tạo ảnh mẫu có hình khối và gradient để kiểm thử khi chưa có ảnh sẵn."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    img = np.stack([xv, yv, np.full_like(xv, 160)], axis=-1)

    cv2.rectangle(img, (60, 60), (260, 220), (40, 120, 240), -1)
    cv2.circle(img, (440, 210), 95, (60, 200, 120), -1)
    cv2.putText(
        img,
        "LAB 1 CV",
        (170, 360),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), img)
    return path


def load_image_cv2(path: Union[str, Path]) -> np.ndarray:
    """Đọc ảnh từ máy tính bằng OpenCV (trả về mảng BGR)."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Không thể đọc ảnh từ đường dẫn: {path}")
    return img


def load_image_pil(path: Union[str, Path]) -> Image.Image:
    """Đọc ảnh từ máy tính bằng Pillow (trả về đối tượng PIL RGB)."""
    return Image.open(path).convert("RGB")


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Giải mã dữ liệu bytes thành mảng ảnh BGR của OpenCV."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Dữ liệu tải lên không phải là hình ảnh hợp lệ.")
    return img


def encode_image_bytes(image: np.ndarray, fmt: str = "png") -> bytes:
    """Mã hóa mảng ảnh OpenCV thành bytes theo định dạng chỉ định (png, jpg, webp, bmp)."""
    ext = fmt.lower().lstrip(".")
    if ext == "jpeg":
        ext = "jpg"
    ok, buf = cv2.imencode(f".{ext}", image)
    if not ok:
        raise ValueError(f"Không thể mã hóa ảnh sang định dạng: {fmt}")
    return buf.tobytes()


def save_image_format(image: np.ndarray, output_path: Union[str, Path]) -> Path:
    """Lưu ảnh đã xử lý xuống đĩa với định dạng dựa theo phần mở rộng của output_path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out), image)
    if not ok:
        raise ValueError(f"Không thể lưu ảnh tới: {out}")
    return out


def convert_color_space(image_bgr: np.ndarray, target_space: str) -> np.ndarray:
    """Chuyển đổi ảnh BGR sang không gian màu RGB, GRAY, HSV hoặc LAB."""
    space = target_space.upper()
    mapping = {
        "BGR": None,
        "RGB": cv2.COLOR_BGR2RGB,
        "GRAY": cv2.COLOR_BGR2GRAY,
        "GRAYSCALE": cv2.COLOR_BGR2GRAY,
        "HSV": cv2.COLOR_BGR2HSV,
        "LAB": cv2.COLOR_BGR2LAB,
    }
    if space not in mapping:
        raise ValueError(f"Không gian màu không được hỗ trợ: {target_space}")
    code = mapping[space]
    return image_bgr.copy() if code is None else cv2.cvtColor(image_bgr, code)


def crop_image(image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Cắt một vùng hình ảnh theo tọa độ (x1, y1) -> (x2, y2)."""
    h, w = image.shape[:2]
    x_start = max(0, min(x1, x2))
    x_end = min(w, max(x1, x2))
    y_start = max(0, min(y1, y2))
    y_end = min(h, max(y1, y2))
    if x_end <= x_start or y_end <= y_start:
        raise ValueError("Vùng cắt không hợp lệ (chiều rộng hoặc chiều cao <= 0).")
    return image[y_start:y_end, x_start:x_end].copy()


def resize_image(
    image: np.ndarray,
    width: Optional[int] = None,
    height: Optional[int] = None,
    scale: Optional[float] = None,
) -> np.ndarray:
    """Thay đổi kích thước ảnh theo tỷ lệ (scale) hoặc kích thước cố định (width, height)."""
    if scale is not None:
        if scale <= 0:
            raise ValueError("Tỷ lệ scale phải lớn hơn 0.")
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(image, None, fx=scale, fy=scale, interpolation=interp)

    h, w = image.shape[:2]
    if width is None and height is None:
        raise ValueError("Cần cung cấp scale hoặc ít nhất width/height.")
    if width is not None and height is None:
        height = max(1, int(h * (width / w)))
    elif height is not None and width is None:
        width = max(1, int(w * (height / h)))
    if width <= 0 or height <= 0:
        raise ValueError("Kích thước width và height phải lớn hơn 0.")
    interp = cv2.INTER_AREA if (width < w or height < h) else cv2.INTER_LINEAR
    return cv2.resize(image, (int(width), int(height)), interpolation=interp)


def draw_line(
    image: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color_bgr: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 3,
) -> np.ndarray:
    """Vẽ đường thẳng lên bản sao của ảnh."""
    canvas = image.copy()
    cv2.line(canvas, pt1, pt2, color_bgr, thickness, cv2.LINE_AA)
    return canvas


def draw_circle(
    image: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    color_bgr: Tuple[int, int, int] = (255, 80, 0),
    thickness: int = 3,
) -> np.ndarray:
    """Vẽ hình tròn lên bản sao của ảnh."""
    canvas = image.copy()
    cv2.circle(canvas, center, radius, color_bgr, thickness, cv2.LINE_AA)
    return canvas


def draw_rectangle(
    image: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color_bgr: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 3,
) -> np.ndarray:
    """Vẽ hình chữ nhật lên bản sao của ảnh."""
    canvas = image.copy()
    cv2.rectangle(canvas, pt1, pt2, color_bgr, thickness, cv2.LINE_AA)
    return canvas


def draw_text(
    image: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float = 1.0,
    color_bgr: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Thêm văn bản lên bản sao của ảnh."""
    canvas = image.copy()
    cv2.putText(
        canvas,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color_bgr,
        thickness,
        cv2.LINE_AA,
    )
    return canvas
