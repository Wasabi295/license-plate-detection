from pathlib import Path
import cv2
import numpy as np
from joblib import load

from config import (
    SVM_MODEL_PATH, GAUSS_KERNEL, SOBEL_KERNEL,
    MORPH_KERNEL_WIDTHS, MORPH_KERNEL_HEIGHT, MORPH_OPEN_KERNEL, DEBUG_MORPH_WIDTH,
    MIN_PLATE_AREA, MAX_PLATE_AREA, MIN_ASPECT, MAX_ASPECT,
    MIN_WIDTH, MIN_HEIGHT, MIN_PRIMARY_SCORE, SVM_SCORE_THRESHOLD, NMS_IOU_THRESHOLD,
)
from utils import build_hog, patch_to_hog, non_max_suppression


class PlateDetector:
    def __init__(self, model_path: Path = SVM_MODEL_PATH):
        self.clf = load(model_path)
        self.hog = build_hog()



    def preprocess(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, GAUSS_KERNEL, 0)
        return gray, blur

    def edges_mask(self, blur):

        sobel_x = cv2.Sobel(blur, cv2.CV_16S, 1, 0, ksize=SOBEL_KERNEL)
        sobel_x = cv2.convertScaleAbs(sobel_x)
        _, binary = cv2.threshold(sobel_x, 0, 255,
                                  cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return sobel_x, binary

    def _close(self, binary, width):
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (width, MORPH_KERNEL_HEIGHT))
        open_k = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_OPEN_KERNEL)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)
        closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_k)
        return closed

    def _filter_contours(self, closed_mask):
        contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < MIN_WIDTH or h < MIN_HEIGHT:
                continue
            area = w * h
            if area < MIN_PLATE_AREA or area > MAX_PLATE_AREA:
                continue
            aspect = w / float(h)
            if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
                continue
            boxes.append((x, y, w, h))
        return boxes

    def candidates(self, binary):

        boxes = []
        for width in MORPH_KERNEL_WIDTHS:
            boxes.extend(self._filter_contours(self._close(binary, width)))
        return boxes



    def score_box(self, gray, box):
        x, y, w, h = box
        patch = gray[y:y + h, x:x + w]
        if patch.size == 0:
            return -np.inf
        feat = patch_to_hog(patch, self.hog).reshape(1, -1)

        return float(self.clf.decision_function(feat)[0])



    def detect(self, bgr, return_debug=False):
        gray, blur = self.preprocess(bgr)
        sobel_x, binary = self.edges_mask(blur)
        cand = self.candidates(binary)

        scored = [(self.score_box(gray, box), box) for box in cand]
        scored.sort(key=lambda t: t[0], reverse=True)


        kept_boxes, kept_scores = [], []
        for rank, (s, box) in enumerate(scored):
            bar = MIN_PRIMARY_SCORE if rank == 0 else SVM_SCORE_THRESHOLD
            if s >= bar:
                kept_boxes.append(box)
                kept_scores.append(s)

        keep_idx = non_max_suppression(kept_boxes, kept_scores, NMS_IOU_THRESHOLD)
        final_boxes = [kept_boxes[i] for i in keep_idx]
        final_scores = [kept_scores[i] for i in keep_idx]

        if return_debug:
            return final_boxes, final_scores, {
                "gray": gray, "blur": blur, "sobel": sobel_x,
                "binary": binary, "closed": self._close(binary, DEBUG_MORPH_WIDTH),
                "candidates": cand,
            }
        return final_boxes, final_scores
