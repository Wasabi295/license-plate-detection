# Romanian License Plate Detection

Detects Romanian license plates in photos using classical computer vision combined with a **HOG + SVM** classifier — no deep learning.

<p>
  <img src="results/Test11_detected.png" width="45%">
  <img src="results/Test12_detected.png" width="45%">
</p>

## How it works

1. **Preprocessing** – grayscale, Gaussian blur, Sobel edge detection on the X axis (plates have strong vertical edges)
2. **Binarisation** – Otsu thresholding
3. **Morphology** – closing with several horizontal kernel widths to merge characters into plate-shaped blobs
4. **Candidate filtering** – contours filtered by area, aspect ratio (2–9) and minimum size
5. **Classification** – each candidate is resized to 128×32, described with **HOG** features and scored by a linear **SVM**
6. **Non-maximum suppression** – overlapping detections are merged using IoU

## Project structure

```
main.py            # CLI entry point
src/
  detect.py        # PlateDetector – the full pipeline
  train_svm.py     # trains the SVM on positive/negative samples
  utils.py         # HOG descriptor, IoU, NMS, drawing helpers
  config.py        # all tunable parameters
  scores.py, diag.py  # debugging / analysis tools
models/plate_svm.joblib   # trained model
test_images/       # sample input images
results/           # example outputs
```

## Usage

```bash
pip install -r requirements.txt

# run on one image or a whole folder
python main.py test_images/
python main.py test_images/Test11.png --show

# also save intermediate steps (sobel / binary / closed / candidates)
python main.py test_images/ --debug
```

To retrain the model, set `POSITIVE_DIR` and `NEGATIVE_DIR` in `src/config.py` and run `python src/train_svm.py`.

## Tech
Python · OpenCV · NumPy · scikit-learn · joblib
