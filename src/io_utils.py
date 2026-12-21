"""I/O utilities for video trimming, metadata extraction, and Colab/Drive cache persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class VideoMetadata:
    """Basic metadata for an input video clip."""

    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Read basic video properties using OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else 0.0
        return VideoMetadata(
            path=str(video_path),
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            duration_sec=duration,
        )
    finally:
        cap.release()


def trim_video(
    input_path: str | Path,
    output_path: str | Path,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    max_height: int = 1080,
) -> VideoMetadata:
    """Trim a video clip to [start_sec, end_sec] and optionally downscale to max_height.

    Keeping clips to 10-20s at 720p-1080p prevents VRAM exhaustion on Colab Free T4 GPU.
    """
    import cv2

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {input_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = (
        min(total_frames, int(round(end_sec * fps)))
        if end_sec is not None and end_sec > start_sec
        else total_frames
    )

    if src_h > max_height:
        scale = max_height / float(src_h)
        out_w = int(round(src_w * scale)) // 2 * 2
        out_h = max_height // 2 * 2
    else:
        out_w, out_h = src_w, src_h

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written = 0
    try:
        for _ in range(start_frame, end_frame):
            ok, frame = cap.read()
            if not ok:
                break
            if (out_w, out_h) != (src_w, src_h):
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(frame)
            written += 1
    finally:
        cap.release()
        writer.release()

    return VideoMetadata(
        path=str(output_path),
        fps=fps,
        frame_count=written,
        width=out_w,
        height=out_h,
        duration_sec=written / fps if fps > 0 else 0.0,
    )


class StepCache:
    """Persist intermediate step JSONs on Google Drive so Colab disconnects resume cleanly."""

    def __init__(self, cache_dir: str | Path, clip_id: str) -> None:
        self.root = Path(cache_dir) / clip_id
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, step_name: str) -> Path:
        return self.root / f"{step_name}.json"

    def exists(self, step_name: str) -> bool:
        return self.path_for(step_name).is_file()

    def load(self, step_name: str) -> Optional[Dict[str, Any]]:
        path = self.path_for(step_name)
        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def save(self, step_name: str, payload: Dict[str, Any]) -> Path:
        path = self.path_for(step_name)
        tmp_path = path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        tmp_path.replace(path)
        return path


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: Dict[str, Any], indent: Optional[int] = 2) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    tmp.replace(out)
    return out
