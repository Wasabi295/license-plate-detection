import sys
from pathlib import Path
import cv2

from config import (
    GAUSS_KERNEL, SOBEL_KERNEL, MORPH_KERNEL, MORPH_OPEN_KERNEL,
    MIN_PLATE_AREA, MAX_PLATE_AREA, MIN_ASPECT, MAX_ASPECT,
    MIN_WIDTH, MIN_HEIGHT,
)


def analyze(path):
    bgr = cv2.imread(path)
    print(f"\n=== {Path(path).name}  shape={bgr.shape} ===")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, GAUSS_KERNEL, 0)
    sx = cv2.convertScaleAbs(cv2.Sobel(blur, cv2.CV_16S, 1, 0, ksize=SOBEL_KERNEL))
    _, binary = cv2.threshold(sx, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL)
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_OPEN_KERNEL)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_k)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    print(f"{len(contours)} contours. Filters: w>={MIN_WIDTH} h>={MIN_HEIGHT} "
          f"area[{MIN_PLATE_AREA},{MAX_PLATE_AREA}] aspect[{MIN_ASPECT},{MAX_ASPECT}]")
    rows = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        asp = w / float(h)
        reasons = []
        if w < MIN_WIDTH: reasons.append("w")
        if h < MIN_HEIGHT: reasons.append("h")
        if area < MIN_PLATE_AREA: reasons.append("area<")
        if area > MAX_PLATE_AREA: reasons.append("area>")
        if asp < MIN_ASPECT: reasons.append("asp<")
        if asp > MAX_ASPECT: reasons.append("asp>")
        rows.append((area, x, y, w, h, asp, "PASS" if not reasons else ",".join(reasons)))
    # show biggest 12 by area
    for area, x, y, w, h, asp, verdict in sorted(rows, reverse=True)[:12]:
        print(f"  x={x:4d} y={y:4d} w={w:4d} h={h:4d} area={area:7d} "
              f"asp={asp:4.1f}  -> {verdict}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
