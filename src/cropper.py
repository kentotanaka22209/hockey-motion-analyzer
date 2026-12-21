"""Step 1: Automatic skater tracking and smoothed cropping using YOLOv8n + OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CropFrameRecord:
    """Crop rectangle and reverse-projection metadata for a single frame."""

    frame_idx: int
    crop_box: List[int]  # [x1, y1, x2, y2] in source video pixels
    crop_x: float  # x1 offset in source video
    crop_y: float  # y1 offset in source video
    scale: float  # output_size / crop_side scale factor (crop -> cropped_video)
    raw_bbox: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "crop_box": self.crop_box,
            "crop_x": round(self.crop_x, 3),
            "crop_y": round(self.crop_y, 3),
            "scale": round(self.scale, 6),
            "raw_bbox": [round(v, 2) for v in self.raw_bbox] if self.raw_bbox else None,
        }


def smooth_bboxes_ema(
    bboxes: Sequence[Optional[Sequence[float]]],
    frame_width: int,
    frame_height: int,
    margin_ratio: float = 0.25,
    ema_alpha: float = 0.2,
    square_crop: bool = False,
) -> List[List[int]]:
    """Smooth raw [x1, y1, x2, y2] bounding boxes with EMA and expand by margin_ratio.

    Missing frames (None) are interpolated linearly from neighboring detections.
    """
    n = len(bboxes)
    if n == 0:
        return []

    cx = np.full(n, np.nan, dtype=np.float64)
    cy = np.full(n, np.nan, dtype=np.float64)
    bw = np.full(n, np.nan, dtype=np.float64)
    bh = np.full(n, np.nan, dtype=np.float64)

    for i, box in enumerate(bboxes):
        if box is not None and len(box) == 4:
            x1, y1, x2, y2 = [float(v) for v in box]
            cx[i] = 0.5 * (x1 + x2)
            cy[i] = 0.5 * (y1 + y2)
            bw[i] = max(16.0, x2 - x1)
            bh[i] = max(16.0, y2 - y1)

    valid = np.isfinite(cx)
    if not np.any(valid):
        # Fallback: full frame
        return [[0, 0, frame_width, frame_height] for _ in range(n)]

    idx = np.arange(n)
    for arr in (cx, cy, bw, bh):
        arr[~valid] = np.interp(idx[~valid], idx[valid], arr[valid])

    # Forward-backward EMA for zero-phase smooth camera follow
    def _ema_zero_phase(arr: np.ndarray, alpha: float) -> np.ndarray:
        fwd = np.empty_like(arr)
        fwd[0] = arr[0]
        for i in range(1, len(arr)):
            fwd[i] = alpha * arr[i] + (1.0 - alpha) * fwd[i - 1]
        bwd = np.empty_like(arr)
        bwd[-1] = fwd[-1]
        for i in range(len(arr) - 2, -1, -1):
            bwd[i] = alpha * fwd[i] + (1.0 - alpha) * bwd[i + 1]
        return bwd

    scx = _ema_zero_phase(cx, ema_alpha)
    scy = _ema_zero_phase(cy, ema_alpha)
    sbw = _ema_zero_phase(bw, ema_alpha)
    sbh = _ema_zero_phase(bh, ema_alpha)

    crops: List[List[int]] = []
    expand = 1.0 + 2.0 * margin_ratio  # +25% on each side -> 1.5x total width/height
    for i in range(n):
        w = sbw[i] * expand
        h = sbh[i] * expand
        if square_crop:
            side = max(w, h)
            w = side
            h = side

        x1 = int(round(scx[i] - w / 2.0))
        y1 = int(round(scy[i] - h / 2.0))
        x2 = int(round(scx[i] + w / 2.0))
        y2 = int(round(scy[i] + h / 2.0))

        # Clamp within frame bounds while preserving crop dimensions where possible
        if x1 < 0:
            x2 = min(frame_width, x2 - x1)
            x1 = 0
        if y1 < 0:
            y2 = min(frame_height, y2 - y1)
            y1 = 0
        if x2 > frame_width:
            x1 = max(0, x1 - (x2 - frame_width))
            x2 = frame_width
        if y2 > frame_height:
            y1 = max(0, y1 - (y2 - frame_height))
            y2 = frame_height

        # Ensure even dimensions >= 32
        x2 = max(x1 + 32, x2)
        y2 = max(y1 + 32, y2)
        x2 = min(frame_width, x2)
        y2 = min(frame_height, y2)
        crops.append([x1, y1, x2, y2])

    return crops


def select_target_detection(
    detections: List[List[float]],
    prev_box: Optional[Sequence[float]] = None,
    frame_center: Tuple[float, float] = (0.0, 0.0),
    target_index: Optional[int] = None,
) -> Optional[List[float]]:
    """Choose the target skater bounding box among detected person boxes.

    On frame 0, uses target_index if provided, otherwise selects the largest person
    closest to the frame center. On subsequent frames, picks the box with highest
    IoU / smallest center distance to prev_box.
    """
    if not detections:
        return None
    if prev_box is None:
        if target_index is not None and 0 <= target_index < len(detections):
            return list(detections[target_index])
        # Score by area penalized by distance from frame center
        best_box = detections[0]
        best_score = -1e18
        fcx, fcy = frame_center
        for box in detections:
            x1, y1, x2, y2 = box[:4]
            area = max(1.0, (x2 - x1) * (y2 - y1))
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            dist = np.hypot(cx - fcx, cy - fcy)
            score = area / (1.0 + 0.002 * dist)
            if score > best_score:
                best_score = score
                best_box = box[:4]
        return list(best_box)

    px1, py1, px2, py2 = prev_box[:4]
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    p_diag = max(1.0, float(np.hypot(px2 - px1, py2 - py1)))

    best_box = None
    best_score = -1e18
    for box in detections:
        x1, y1, x2, y2 = box[:4]
        ix1, iy1 = max(x1, px1), max(y1, py1)
        ix2, iy2 = min(x2, px2), min(y2, py2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = (x2 - x1) * (y2 - y1) + (px2 - px1) * (py2 - py1) - inter
        iou = inter / union if union > 0 else 0.0
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        norm_dist = float(np.hypot(cx - pcx, cy - pcy)) / p_diag
        score = 2.0 * iou - norm_dist
        if score > best_score:
            best_score = score
            best_box = box[:4]
    return list(best_box) if best_box is not None else None


def backproject_point(
    x_crop: float,
    y_crop: float,
    crop_record: Dict[str, Any],
) -> Tuple[float, float]:
    """Map a point from cropped video coordinates back into original video pixels."""
    scale = float(crop_record.get("scale", 1.0)) or 1.0
    crop_x = float(crop_record.get("crop_x", 0.0))
    crop_y = float(crop_record.get("crop_y", 0.0))
    return (crop_x + x_crop / scale, crop_y + y_crop / scale)


class SkaterCropper:
    """Track and crop the target skater across all video frames using YOLOv8n."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        conf_threshold: float = 0.3,
        margin_ratio: float = 0.25,
        ema_alpha: float = 0.2,
        output_size: int = 640,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.margin_ratio = margin_ratio
        self.ema_alpha = ema_alpha
        self.output_size = output_size
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)
        return self._model

    def detect_first_frame_candidates(self, video_path: str | Path) -> Tuple[np.ndarray, List[List[float]]]:
        """Return first frame RGB image and detected person bounding boxes for ID selection."""
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        ok, frame_bgr = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Failed to read first frame from {video_path}")

        model = self._get_model()
        results = model.predict(
            frame_bgr,
            classes=[0],  # COCO class 0 = person
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        boxes: List[List[float]] = []
        if results and results[0].boxes is not None:
            for xyxy in results[0].boxes.xyxy.cpu().numpy():
                boxes.append([float(v) for v in xyxy])
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return frame_rgb, boxes

    def run(
        self,
        video_path: str | Path,
        output_video_path: Optional[str | Path] = None,
        target_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run YOLOv8n skater detection, EMA-smooth crop boxes, and optionally write cropped video."""
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        model = self._get_model()

        raw_bboxes: List[Optional[List[float]]] = []
        prev_box: Optional[List[float]] = None
        frame_center = (width * 0.5, height * 0.5)

        frame_idx = 0
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                results = model.predict(
                    frame_bgr,
                    classes=[0],
                    conf=self.conf_threshold,
                    device=self.device,
                    verbose=False,
                )
                detections: List[List[float]] = []
                if results and results[0].boxes is not None:
                    for xyxy in results[0].boxes.xyxy.cpu().numpy():
                        detections.append([float(v) for v in xyxy])

                chosen = select_target_detection(
                    detections,
                    prev_box=prev_box,
                    frame_center=frame_center,
                    target_index=target_index if frame_idx == 0 else None,
                )
                if chosen is not None:
                    prev_box = chosen
                raw_bboxes.append(chosen)
                frame_idx += 1
        finally:
            cap.release()

        crop_boxes = smooth_bboxes_ema(
            raw_bboxes,
            frame_width=width,
            frame_height=height,
            margin_ratio=self.margin_ratio,
            ema_alpha=self.ema_alpha,
            square_crop=True,
        )

        records: List[CropFrameRecord] = []
        out_size = self.output_size

        writer = None
        if output_video_path is not None:
            out_path = Path(output_video_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_size, out_size))

        cap = cv2.VideoCapture(str(video_path))
        try:
            for i, box in enumerate(crop_boxes):
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                x1, y1, x2, y2 = box
                crop_w = max(1, x2 - x1)
                crop_h = max(1, y2 - y1)
                scale = float(out_size) / float(max(crop_w, crop_h))

                if writer is not None:
                    cropped = frame_bgr[y1:y2, x1:x2]
                    # Letterbox to square if near border
                    resized_w = max(1, int(round(crop_w * scale)))
                    resized_h = max(1, int(round(crop_h * scale)))
                    resized = cv2.resize(cropped, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
                    canvas = np.zeros((out_size, out_size, 3), dtype=np.uint8)
                    canvas[:resized_h, :resized_w] = resized
                    writer.write(canvas)

                records.append(
                    CropFrameRecord(
                        frame_idx=i,
                        crop_box=box,
                        crop_x=float(x1),
                        crop_y=float(y1),
                        scale=scale,
                        raw_bbox=raw_bboxes[i],
                    )
                )
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        return {
            "source_width": width,
            "source_height": height,
            "fps": fps,
            "output_size": out_size,
            "frame_count": len(records),
            "cropped_video_path": str(output_video_path) if output_video_path else None,
            "frames": [r.to_dict() for r in records],
        }
