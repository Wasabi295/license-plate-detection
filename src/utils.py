from pathlib import Path
import cv2
import numpy as np

from config import (
    HOG_WIN_SIZE, HOG_BLOCK_SIZE, HOG_BLOCK_STRIDE,
    HOG_CELL_SIZE, HOG_NBINS,
)

IMAGE_EXTS = {".bmp", ".jpg", ".jpeg", ".png"}


def list_images(folder: Path):
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def build_hog() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        _winSize=HOG_WIN_SIZE,
        _blockSize=HOG_BLOCK_SIZE,
        _blockStride=HOG_BLOCK_STRIDE,
        _cellSize=HOG_CELL_SIZE,
        _nbins=HOG_NBINS,
    )


def patch_to_hog(gray_patch: np.ndarray, hog: cv2.HOGDescriptor) -> np.ndarray:
    """Resize a grayscale patch to the HOG window and return its descriptor."""
    if gray_patch.ndim == 3:
        gray_patch = cv2.cvtColor(gray_patch, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray_patch, HOG_WIN_SIZE, interpolation=cv2.INTER_AREA)
    return hog.compute(resized).flatten()


def iou(box_a, box_b) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def non_max_suppression(boxes, scores, iou_thresh: float):

    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    kept = []
    while order:
        i = order.pop(0)
        kept.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < iou_thresh]
    return kept


def draw_boxes(image, boxes, scores=None, color=(0, 255, 0), thickness=2):
    out = image.copy()
    for k, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        if scores is not None:
            label = f"{scores[k]:.2f}"
            cv2.putText(out, label, (x, max(0, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out
