import sys
from pathlib import Path
import cv2

from detect import PlateDetector


def main(paths):
    det = PlateDetector()
    for p in paths:
        bgr = cv2.imread(p)
        gray, blur = det.preprocess(bgr)
        _, binary = det.edges_mask(blur)
        cand = det.candidates(binary)
        scored = sorted(((det.score_box(gray, b), b) for b in cand),
                        reverse=True, key=lambda t: t[0])
        print(f"\n=== {Path(p).name}  ({len(cand)} candidates) ===")
        for s, (x, y, w, h) in scored[:8]:
            print(f"  score={s:+6.2f}  x={x:4d} y={y:4d} w={w:4d} h={h:4d} asp={w/h:4.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
