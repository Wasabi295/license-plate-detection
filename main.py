import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import cv2

from config import OUTPUT_DIR, SVM_MODEL_PATH
from detect import PlateDetector
from utils import draw_boxes, list_images, IMAGE_EXTS


def process_one(detector: PlateDetector, image_path: Path, out_dir: Path,
                show: bool, save_debug: bool):
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"  ! cannot read {image_path}")
        return

    if save_debug:
        boxes, scores, dbg = detector.detect(img, return_debug=True)
    else:
        boxes, scores = detector.detect(img)
        dbg = None

    out = draw_boxes(img, boxes, scores)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{image_path.stem}_detected.png"
    cv2.imwrite(str(out_path), out)
    print(f"  -> {out_path.name}  ({len(boxes)} plate(s))")

    if save_debug and dbg is not None:
        cv2.imwrite(str(out_dir / f"{image_path.stem}_1_sobel.png"), dbg["sobel"])
        cv2.imwrite(str(out_dir / f"{image_path.stem}_2_binary.png"), dbg["binary"])
        cv2.imwrite(str(out_dir / f"{image_path.stem}_3_closed.png"), dbg["closed"])
        cand_img = draw_boxes(img, dbg["candidates"], color=(0, 200, 255), thickness=1)
        cv2.imwrite(str(out_dir / f"{image_path.stem}_4_candidates.png"), cand_img)

    if show:
        cv2.imshow("detection", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Romanian license-plate detector.")
    ap.add_argument("input", help="Path to an image or a folder of images.")
    ap.add_argument("--model", default=str(SVM_MODEL_PATH),
                    help="Path to the trained SVM (.joblib).")
    ap.add_argument("--out", default=str(OUTPUT_DIR),
                    help="Output directory.")
    ap.add_argument("--show", action="store_true",
                    help="Open a window for each result.")
    ap.add_argument("--debug", action="store_true",
                    help="Also save intermediate pipeline images.")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        sys.exit(f"Model not found: {model_path}\nRun: python src/train_svm.py")

    detector = PlateDetector(model_path)
    input_path = Path(args.input)
    out_dir = Path(args.out)

    if input_path.is_dir():
        files = list_images(input_path)
        print(f"Processing {len(files)} image(s) from {input_path}")
        for p in files:
            print(p.name)
            process_one(detector, p, out_dir, args.show, args.debug)
    elif input_path.is_file() and input_path.suffix.lower() in IMAGE_EXTS:
        process_one(detector, input_path, out_dir, args.show, args.debug)
    else:
        sys.exit(f"Not an image or folder: {input_path}")


if __name__ == "__main__":
    main()
