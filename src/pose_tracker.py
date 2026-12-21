"""Step 2: 33-point skeleton pose estimation (MediaPipe Pose / RTMPose WholeBody) + Kalman/Savitzky-Golay smoothing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter

# Canonical landmark names mapped from MediaPipe Pose 33 landmarks
MEDIAPIPE_LANDMARK_MAP: Dict[int, str] = {
    0: "nose",
    2: "l_eye",
    5: "r_eye",
    7: "l_ear",
    8: "r_ear",
    11: "l_shoulder",
    12: "r_shoulder",
    13: "l_elbow",
    14: "r_elbow",
    15: "l_wrist",
    16: "r_wrist",
    23: "l_hip",
    24: "r_hip",
    25: "l_knee",
    26: "r_knee",
    27: "l_ankle",
    28: "r_ankle",
    29: "l_heel",
    30: "r_heel",
    31: "l_foot",
    32: "r_foot",
}

# COCO-WholeBody (133 pts, RTMPose) index mapping to the same canonical joint keys
RTMPOSE_WHOLEBODY_MAP: Dict[int, str] = {
    0: "nose",
    1: "l_eye",
    2: "r_eye",
    3: "l_ear",
    4: "r_ear",
    5: "l_shoulder",
    6: "r_shoulder",
    7: "l_elbow",
    8: "r_elbow",
    9: "l_wrist",
    10: "r_wrist",
    11: "l_hip",
    12: "r_hip",
    13: "l_knee",
    14: "r_knee",
    15: "l_ankle",
    16: "r_ankle",
    17: "l_foot",  # left big toe
    19: "l_heel",
    20: "r_foot",  # right big toe
    22: "r_heel",
}


def kalman_smooth_1d(
    values: np.ndarray,
    process_var: float = 1e-2,
    measurement_var: float = 1.0,
) -> np.ndarray:
    """Apply a constant-velocity 1D Kalman filter + Rauch-Tung-Striebel smoother."""
    n = len(values)
    if n <= 2:
        return values.astype(np.float64).copy()

    # State: [position, velocity]
    F = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    H = np.array([[1.0, 0.0]], dtype=np.float64)
    Q = process_var * np.array([[0.25, 0.5], [0.5, 1.0]], dtype=np.float64)
    R = np.array([[measurement_var]], dtype=np.float64)

    x_filt = np.zeros((n, 2), dtype=np.float64)
    P_filt = np.zeros((n, 2, 2), dtype=np.float64)
    x_pred = np.zeros((n, 2), dtype=np.float64)
    P_pred = np.zeros((n, 2, 2), dtype=np.float64)

    x = np.array([float(values[0]), float(values[1] - values[0])], dtype=np.float64)
    P = np.eye(2, dtype=np.float64) * 10.0

    for t in range(n):
        if t > 0:
            x = F @ x
            P = F @ P @ F.T + Q
        x_pred[t] = x
        P_pred[t] = P

        z = float(values[t])
        if np.isfinite(z):
            y = z - (H @ x)[0]
            S = (H @ P @ H.T + R)[0, 0]
            K = (P @ H.T)[:, 0] / max(S, 1e-12)
            x = x + K * y
            P = (np.eye(2) - np.outer(K, H[0])) @ P

        x_filt[t] = x
        P_filt[t] = P

    # RTS backward smoothing pass
    x_smooth = x_filt.copy()
    for t in range(n - 2, -1, -1):
        try:
            C = P_filt[t] @ F.T @ np.linalg.inv(P_pred[t + 1])
        except np.linalg.LinAlgError:
            C = np.zeros((2, 2), dtype=np.float64)
        x_smooth[t] = x_filt[t] + C @ (x_smooth[t + 1] - x_pred[t + 1])

    return x_smooth[:, 0]


def interpolate_and_smooth_pose_sequence(
    raw_frames: List[Dict[str, Tuple[float, float, float]]],
    min_visibility: float = 0.5,
    method: str = "kalman",
    savgol_window: int = 7,
    savgol_polyorder: int = 2,
    kalman_process_var: float = 0.05,
    kalman_measurement_var: float = 1.5,
) -> List[Dict[str, List[float]]]:
    """Interpolate frames with visibility < min_visibility and smooth each joint track.

    Args:
        raw_frames: list of frame dicts mapping joint_name -> (x, y, visibility).
        min_visibility: frames below this visibility threshold are linearly interpolated.
        method: "kalman" or "savgol".

    Returns:
        list of frame dicts mapping joint_name -> [x_smooth, y_smooth, visibility].
    """
    n = len(raw_frames)
    if n == 0:
        return []

    all_joints = sorted({j for frame in raw_frames for j in frame.keys()})
    idx = np.arange(n)

    smoothed_tracks: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for joint in all_joints:
        xs = np.full(n, np.nan, dtype=np.float64)
        ys = np.full(n, np.nan, dtype=np.float64)
        vs = np.zeros(n, dtype=np.float64)

        for i, frame in enumerate(raw_frames):
            if joint in frame:
                x, y, v = frame[joint]
                vs[i] = float(v)
                if v >= min_visibility and np.isfinite(x) and np.isfinite(y):
                    xs[i] = float(x)
                    ys[i] = float(y)

        valid = np.isfinite(xs) & np.isfinite(ys)
        if not np.any(valid):
            # Fall back to all finite points even if visibility < threshold
            for i, frame in enumerate(raw_frames):
                if joint in frame:
                    x, y, _ = frame[joint]
                    if np.isfinite(x) and np.isfinite(y):
                        xs[i] = float(x)
                        ys[i] = float(y)
            valid = np.isfinite(xs) & np.isfinite(ys)

        if not np.any(valid):
            continue

        xs[~valid] = np.interp(idx[~valid], idx[valid], xs[valid])
        ys[~valid] = np.interp(idx[~valid], idx[valid], ys[valid])

        if method == "savgol" and n >= 5:
            win = min(savgol_window, n if n % 2 == 1 else n - 1)
            win = max(3, win)
            poly = min(savgol_polyorder, win - 1)
            xs_s = savgol_filter(xs, window_length=win, polyorder=poly)
            ys_s = savgol_filter(ys, window_length=win, polyorder=poly)
        else:
            xs_s = kalman_smooth_1d(
                xs,
                process_var=kalman_process_var,
                measurement_var=kalman_measurement_var,
            )
            ys_s = kalman_smooth_1d(
                ys,
                process_var=kalman_process_var,
                measurement_var=kalman_measurement_var,
            )

        smoothed_tracks[joint] = (xs_s, ys_s, vs)

    output: List[Dict[str, List[float]]] = []
    for i in range(n):
        frame_out: Dict[str, List[float]] = {}
        for joint, (xs_s, ys_s, vs) in smoothed_tracks.items():
            frame_out[joint] = [
                round(float(xs_s[i]), 3),
                round(float(ys_s[i]), 3),
                round(float(vs[i]), 3),
            ]
        output.append(frame_out)

    return output


class PoseTracker:
    """Run MediaPipe Pose (33 pts) or optional RTMPose WholeBody and smooth trajectories."""

    def __init__(
        self,
        backend: str = "mediapipe",
        model_complexity: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        min_visibility: float = 0.5,
        smooth_method: str = "kalman",
    ) -> None:
        if backend not in ("mediapipe", "rtmpose"):
            raise ValueError(f"Unsupported pose backend: {backend}")
        self.backend = backend
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.min_visibility = min_visibility
        self.smooth_method = smooth_method

    def _ensure_pose_landmarker_model(self) -> Path:
        """Download and cache the official MediaPipe PoseLandmarker .task bundle."""
        import urllib.request

        variant_map = {
            0: (
                "pose_landmarker_lite.task",
                [
                    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
                    "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task",
                ],
            ),
            1: (
                "pose_landmarker_full.task",
                [
                    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
                    "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task",
                ],
            ),
            2: (
                "pose_landmarker_heavy.task",
                [
                    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
                    "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Heavy/resolve/main/pose_landmarker_heavy.task",
                ],
            ),
        }
        filename, urls = variant_map.get(self.model_complexity, variant_map[2])
        cache_dir = Path.home() / ".cache" / "hockey_motion_analyzer" / "models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / filename

        if model_path.is_file() and model_path.stat().st_size > 100_000:
            return model_path

        last_err: Optional[Exception] = None
        for url in urls:
            try:
                tmp_path = model_path.with_suffix(".task.tmp")
                urllib.request.urlretrieve(url, str(tmp_path))
                if tmp_path.is_file() and tmp_path.stat().st_size > 100_000:
                    tmp_path.replace(model_path)
                    return model_path
            except Exception as exc:
                last_err = exc

        raise RuntimeError(
            f"Failed to download MediaPipe PoseLandmarker model ({filename}): {last_err}"
        )

    def _run_mediapipe_tasks(
        self, video_path: str | Path
    ) -> Tuple[List[Dict[str, Tuple[float, float, float]]], float]:
        """Run 33-point pose estimation via MediaPipe Tasks API (mediapipe >= 0.10.30 / 1.x)."""
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_path = self._ensure_pose_landmarker_model()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

        raw_frames: List[Dict[str, Tuple[float, float, float]]] = []
        frame_idx = 0
        last_ts_ms = -1

        with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
            try:
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                    ts_ms = int(round(frame_idx * 1000.0 / max(fps, 1.0)))
                    if ts_ms <= last_ts_ms:
                        ts_ms = last_ts_ms + 1
                    last_ts_ms = ts_ms

                    res = landmarker.detect_for_video(mp_image, ts_ms)
                    frame_dict: Dict[str, Tuple[float, float, float]] = {}
                    if res.pose_landmarks and len(res.pose_landmarks) > 0:
                        lms = res.pose_landmarks[0]
                        for lm_idx, name in MEDIAPIPE_LANDMARK_MAP.items():
                            if lm_idx < len(lms):
                                lm = lms[lm_idx]
                                vis = float(
                                    lm.visibility
                                    if getattr(lm, "visibility", None) is not None
                                    else 1.0
                                )
                                frame_dict[name] = (
                                    float(lm.x) * width,
                                    float(lm.y) * height,
                                    vis,
                                )
                    raw_frames.append(frame_dict)
                    frame_idx += 1
            finally:
                cap.release()

        return raw_frames, fps

    def _run_mediapipe_legacy(
        self, video_path: str | Path
    ) -> Tuple[List[Dict[str, Tuple[float, float, float]]], float]:
        """Fallback for legacy mediapipe <= 0.10.21 where mp.solutions.pose exists."""
        import cv2
        import mediapipe as mp

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        raw_frames: List[Dict[str, Tuple[float, float, float]]] = []
        mp_pose = mp.solutions.pose

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.model_complexity,
            smooth_landmarks=True,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        ) as pose:
            try:
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    res = pose.process(rgb)
                    frame_dict: Dict[str, Tuple[float, float, float]] = {}
                    if res.pose_landmarks:
                        for lm_idx, name in MEDIAPIPE_LANDMARK_MAP.items():
                            lm = res.pose_landmarks.landmark[lm_idx]
                            frame_dict[name] = (
                                float(lm.x) * width,
                                float(lm.y) * height,
                                float(lm.visibility),
                            )
                    raw_frames.append(frame_dict)
            finally:
                cap.release()

        return raw_frames, fps

    def _run_mediapipe(
        self, video_path: str | Path
    ) -> Tuple[List[Dict[str, Tuple[float, float, float]]], float]:
        # Prefer modern Tasks API (required for mediapipe >= 0.10.30 / 1.x)
        try:
            from mediapipe.tasks.python import vision as mp_vision

            if hasattr(mp_vision, "PoseLandmarker"):
                return self._run_mediapipe_tasks(video_path)
        except ImportError:
            pass

        import mediapipe as mp

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            return self._run_mediapipe_legacy(video_path)

        raise RuntimeError(
            "Installed mediapipe package provides neither Tasks API "
            "(mediapipe.tasks.python.vision.PoseLandmarker) nor legacy mp.solutions.pose. "
            "Please run `pip install -U mediapipe`."
        )

    def _run_rtmpose(self, video_path: str | Path) -> Tuple[List[Dict[str, Tuple[float, float, float]]], float]:
        """Optional high-accuracy RTMPose WholeBody backend for bulky ice hockey gear."""
        import cv2
        from rtmlib import Wholebody

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)

        wholebody = Wholebody(mode="balanced", backend="onnxruntime", device="cuda")
        raw_frames: List[Dict[str, Tuple[float, float, float]]] = []
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                keypoints, scores = wholebody(frame_bgr)
                frame_dict: Dict[str, Tuple[float, float, float]] = {}
                if len(keypoints) > 0:
                    # Pick highest average confidence person in the cropped frame
                    best_i = int(np.argmax(np.mean(scores, axis=1)))
                    kpts = keypoints[best_i]
                    scrs = scores[best_i]
                    for idx_k, name in RTMPOSE_WHOLEBODY_MAP.items():
                        if idx_k < len(kpts):
                            frame_dict[name] = (
                                float(kpts[idx_k][0]),
                                float(kpts[idx_k][1]),
                                float(scrs[idx_k]),
                            )
                raw_frames.append(frame_dict)
        finally:
            cap.release()
        return raw_frames, fps

    def run(
        self,
        video_path: str | Path,
        crop_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Extract 33-point skeleton, optionally reverse-project to source pixels, and smooth."""
        if self.backend == "rtmpose":
            raw_frames, fps = self._run_rtmpose(video_path)
        else:
            raw_frames, fps = self._run_mediapipe(video_path)

        # If crop_data is provided, map cropped-video pixel coordinates back to original video pixels
        if crop_data is not None and crop_data.get("frames"):
            crop_frames = crop_data["frames"]
            projected_frames: List[Dict[str, Tuple[float, float, float]]] = []
            for i, frame_dict in enumerate(raw_frames):
                if i < len(crop_frames):
                    cf = crop_frames[i]
                    scale = float(cf.get("scale", 1.0)) or 1.0
                    cx = float(cf.get("crop_x", 0.0))
                    cy = float(cf.get("crop_y", 0.0))
                    projected_frames.append(
                        {
                            k: (cx + x / scale, cy + y / scale, v)
                            for k, (x, y, v) in frame_dict.items()
                        }
                    )
                else:
                    projected_frames.append(frame_dict)
            raw_frames = projected_frames

        smoothed = interpolate_and_smooth_pose_sequence(
            raw_frames,
            min_visibility=self.min_visibility,
            method=self.smooth_method,
        )

        return {
            "backend": self.backend,
            "smooth_method": self.smooth_method,
            "fps": fps,
            "frame_count": len(smoothed),
            "frames": smoothed,
        }
