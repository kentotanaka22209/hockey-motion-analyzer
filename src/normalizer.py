"""Step 4a: Spatial normalization (pelvis origin, torso-length scaling, horizontal mirroring)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _swap_lr_name(name: str) -> str:
    """Swap left/right prefix when mirroring coordinates horizontally."""
    if name.startswith("l_"):
        return "r_" + name[2:]
    if name.startswith("r_"):
        return "l_" + name[2:]
    return name


def _midpoint(p1: Optional[Sequence[float]], p2: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    if p1 is not None and p2 is not None:
        return 0.5 * (np.array(p1[:2], dtype=np.float64) + np.array(p2[:2], dtype=np.float64))
    if p1 is not None:
        return np.array(p1[:2], dtype=np.float64)
    if p2 is not None:
        return np.array(p2[:2], dtype=np.float64)
    return None


def compute_pelvis_and_torso(
    pose_px: Dict[str, Sequence[float]],
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Compute pelvis center (hip_center) and torso length (hip_center -> shoulder_center)."""
    hip_center = _midpoint(pose_px.get("l_hip"), pose_px.get("r_hip"))
    shoulder_center = _midpoint(pose_px.get("l_shoulder"), pose_px.get("r_shoulder"))
    if hip_center is None or shoulder_center is None:
        return hip_center, None
    torso_len = float(np.linalg.norm(shoulder_center - hip_center))
    if torso_len < 1e-6:
        return hip_center, None
    return hip_center, torso_len


def normalize_sequence(
    pose_frames_px: List[Dict[str, Sequence[float]]],
    track_frames_px: Optional[List[Dict[str, Sequence[float]]]] = None,
    mirror_x: bool = False,
    use_median_torso_scale: bool = True,
) -> Dict[str, Any]:
    """Normalize pose and stick/puck pixel coordinates per frame.

    Normalization rules (per design spec):
    - Origin: hip_center (midpoint of l_hip & r_hip) -> (0, 0).
    - Scale: torso_length (distance between shoulder_center and hip_center) -> 1.0.
      Using torso length instead of shoulder width makes inline (unpadded) and
      ice hockey (bulky shoulder pads) directly comparable.
    - Mirroring: when mirror_x=True, negate X relative to hip_center and swap l_* / r_* keys.
    """
    n = len(pose_frames_px)
    if track_frames_px is None:
        track_frames_px = [{} for _ in range(n)]

    hip_centers: List[Optional[np.ndarray]] = []
    torso_lengths: List[Optional[float]] = []

    for frame in pose_frames_px:
        hc, tl = compute_pelvis_and_torso(frame)
        hip_centers.append(hc)
        torso_lengths.append(tl)

    valid_tl = [tl for tl in torso_lengths if tl is not None and tl > 1.0]
    median_torso = float(np.median(valid_tl)) if valid_tl else 100.0

    # Fill missing hip centers with nearest valid value
    last_hc = np.array([0.0, 0.0], dtype=np.float64)
    for hc in hip_centers:
        if hc is not None:
            last_hc = hc
            break

    norm_frames: List[Dict[str, Any]] = []
    hip_y_raw: List[float] = []
    torso_raw_list: List[float] = []

    for i in range(n):
        hc = hip_centers[i]
        if hc is None:
            hc = last_hc
        else:
            last_hc = hc

        tl = torso_lengths[i]
        if tl is None or tl <= 1.0:
            tl = median_torso

        # Smooth per-frame scale against median to avoid noisy frame-to-frame zoom jitter
        scale = median_torso if use_median_torso_scale else tl
        sign_x = -1.0 if mirror_x else 1.0

        pose_norm: Dict[str, List[float]] = {}
        for joint_name, coords in pose_frames_px[i].items():
            dx = (float(coords[0]) - float(hc[0])) / scale * sign_x
            dy = (float(coords[1]) - float(hc[1])) / scale
            out_name = _swap_lr_name(joint_name) if mirror_x else joint_name
            pose_norm[out_name] = [round(dx, 4), round(dy, 4)]

        tracks_norm: Dict[str, List[float]] = {}
        t_frame = track_frames_px[i] if i < len(track_frames_px) else {}
        for track_name, coords in t_frame.items():
            dx = (float(coords[0]) - float(hc[0])) / scale * sign_x
            dy = (float(coords[1]) - float(hc[1])) / scale
            tracks_norm[track_name] = [round(dx, 4), round(dy, 4)]

        hip_y_raw.append(float(hc[1]))
        torso_raw_list.append(float(tl))

        norm_frames.append(
            {
                "pose_norm": pose_norm,
                "tracks_norm": tracks_norm,
                "hip_center_raw": [round(float(hc[0]), 2), round(float(hc[1]), 2)],
                "torso_length_raw": round(float(tl), 2),
            }
        )

    return {
        "mirror_x": mirror_x,
        "scale_unit": "torso_length",
        "median_torso_length_px": round(median_torso, 3),
        "hip_y_raw": hip_y_raw,
        "torso_length_raw": torso_raw_list,
        "frames": norm_frames,
    }
