"""Cấu hình đường dẫn và thông số mặc định cho LAB 1."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
DEFAULT_SAMPLE_IMAGE = DATA_RAW_DIR / "sample.jpg"
