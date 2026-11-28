import time
import cv2
import numpy as np
from joblib import dump
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

from config import (
    POSITIVE_DIR, NEGATIVE_DIR, MODELS_DIR, SVM_MODEL_PATH, HOG_WIN_SIZE,
)
from utils import list_images, build_hog, patch_to_hog


def extract_features(folder, label, hog, max_samples=None):
    files = list_images(folder)
    if max_samples is not None:
        files = files[:max_samples]
    feats, labels, skipped = [], [], 0
    for p in files:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            skipped += 1
            continue
        try:
            feats.append(patch_to_hog(img, hog))
            labels.append(label)
        except cv2.error:
            skipped += 1
    print(f"  {folder.name}: {len(feats)} ok, {skipped} skipped")
    return feats, labels


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"HOG window: {HOG_WIN_SIZE}")
    hog = build_hog()

    print("Extracting features...")
    t0 = time.time()
    pos_f, pos_y = extract_features(POSITIVE_DIR, 1, hog)
    neg_f, neg_y = extract_features(NEGATIVE_DIR, 0, hog)

    X = np.vstack(pos_f + neg_f).astype(np.float32)
    y = np.array(pos_y + neg_y, dtype=np.int32)
    print(f"Feature matrix: {X.shape}  (extracted in {time.time()-t0:.1f}s)")

    print("Training LinearSVC...")
    t0 = time.time()
    clf = LinearSVC(C=1.0, max_iter=5000)
    clf.fit(X, y)
    print(f"Trained in {time.time()-t0:.1f}s")

    y_pred = clf.predict(X)
    print("\nTraining-set report:")
    print(classification_report(y, y_pred, target_names=["negative", "plate"]))

    dump(clf, SVM_MODEL_PATH)
    print(f"Saved -> {SVM_MODEL_PATH}")


if __name__ == "__main__":
    main()
