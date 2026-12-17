"""Hàm hỗ trợ hiển thị ảnh trong Jupyter Notebook bằng Matplotlib."""

from typing import Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


def show_images(
    items: Sequence[Tuple[str, np.ndarray, bool]],
    figsize: Tuple[int, int] = (14, 5),
) -> None:
    """Hiển thị danh sách (tiêu đề, mảng ảnh, is_bgr) trên cùng một hàng."""
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, (title, img, is_bgr) in zip(axes, items):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        elif is_bgr:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()
