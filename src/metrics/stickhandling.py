"""Step 5b: Stickhandling biomechanics metrics (look-up ratio, hand spacing, control zone width, dribble tempo)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import savgol_filter


def _midpoint(p1: Optional[Sequence[float]], p2: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    if p1 is not None and p2 is not None:
        return 0.5 * (np.array(p1[:2], dtype=np.float64) + np.array(p2[:2], dtype=np.float64))
    if p1 is not None:
        return np.array(p1[:2], dtype=np.float64)
    if p2 is not None:
        return np.array(p2[:2], dtype=np.float64)
    return None


def estimate_head_pitch_deg(pose_norm: Dict[str, Sequence[float]]) -> Optional[float]:
    """Estimate downward head pitch proxy in degrees from face landmarks (ears, eyes, nose).

    Positive values indicate looking downward (nose drops below ear-eye line).
    Works in both frontal view (vertical offset between ears/eyes and nose) and side view.
    """
    nose = pose_norm.get("nose")
    if nose is None:
        return None
    ear_mid = _midpoint(pose_norm.get("l_ear"), pose_norm.get("r_ear"))
    eye_mid = _midpoint(pose_norm.get("l_eye"), pose_norm.get("r_eye"))
    nose_arr = np.array(nose[:2], dtype=np.float64)

    if ear_mid is not None:
        # Use inter-ear width (in frontal view) or a torso-proportional fallback (~0.20 torso lengths)
        # so neutral head-up posture (~0.02-0.04 torso length nose drop) reads ~6-12 deg,
        # while tilting the chin down toward the puck (>0.08 torso length drop) exceeds 22 deg.
        l_ear = pose_norm.get("l_ear")
        r_ear = pose_norm.get("r_ear")
        ear_width = (
            float(np.linalg.norm(np.array(l_ear[:2]) - np.array(r_ear[:2])))
            if (l_ear is not None and r_ear is not None)
            else 0.0
        )
        head_scale = max(0.20, ear_width * 0.95)
        dy = float(nose_arr[1] - ear_mid[1])
        ratio = np.clip(dy / head_scale, -1.0, 1.0)
        return float(np.degrees(np.arcsin(ratio)))

    if eye_mid is not None:
        dy = float(nose_arr[1] - eye_mid[1])
        ratio = np.clip((dy - 0.05) / 0.18, -1.0, 1.0)
        return float(np.degrees(np.arcsin(ratio)))

    return None


def compute_dribble_tempo_hz(
    puck_x: np.ndarray,
    fps: float,
    min_velocity_torso_per_sec: float = 0.25,
) -> Optional[float]:
    """Compute puck side-to-side reversal frequency (reversals per second = Hz).

    Smooths puck.x, computes dx/dt, and counts sign reversals exceeding a deadband
    to reject micro-jitter.
    """
    valid = np.isfinite(puck_x)
    n = len(puck_x)
    if np.sum(valid) < 8 or fps <= 0:
        return None

    idx = np.arange(n)
    x = puck_x.astype(np.float64).copy()
    x[~valid] = np.interp(idx[~valid], idx[valid], x[valid])

    # Smooth gently to remove tracking jitter before differentiating
    win = min(9, n if n % 2 == 1 else n - 1)
    if win >= 5:
        x_s = savgol_filter(x, window_length=win, polyorder=2)
    else:
        x_s = x

    vx = np.gradient(x_s) * fps  # torso_length / sec
    # Determine dominant direction state (+1 right, -1 left) with deadband hysteresis
    state = 0
    reversals = 0
    for v in vx:
        if v > min_velocity_torso_per_sec:
            if state == -1:
                reversals += 1
            state = 1
        elif v < -min_velocity_torso_per_sec:
            if state == 1:
                reversals += 1
            state = -1

    duration_sec = max(1e-6, (n - 1) / fps)
    return round(float(reversals / duration_sec), 2)


def compute_stickhandling_metrics(
    norm_frames: List[Dict[str, Any]],
    fps: float = 60.0,
    head_down_threshold_deg: float = 22.0,
) -> Dict[str, Any]:
    """Compute per-frame and summary stickhandling metrics.

    Metrics implemented (per design spec):
    1. Look-up ratio: fraction of frames where head pitch does NOT exceed downward threshold.
    2. Hand spacing: distance between l_wrist & r_wrist + torso center to hands midpoint (torso_length ratio).
    3. Control zone width: puck.x travel range divided by average torso width (shoulder width).
    4. Dribble tempo (Hz): frequency of puck.x velocity sign reversals (reversals/sec).
    """
    n = len(norm_frames)
    per_frame: List[Dict[str, Any]] = []

    head_down_flags: List[bool] = []
    hand_spacings: List[float] = []
    hand_torso_dists: List[float] = []
    shoulder_widths: List[float] = []
    puck_xs = np.full(n, np.nan, dtype=np.float64)

    for i, f in enumerate(norm_frames):
        p = f.get("pose_norm", {})
        t = f.get("tracks_norm", {})

        pitch = estimate_head_pitch_deg(p)
        head_down: Optional[bool] = None
        if pitch is not None:
            head_down = bool(pitch > head_down_threshold_deg)
            head_down_flags.append(head_down)

        lw = p.get("l_wrist")
        rw = p.get("r_wrist")
        hand_spacing: Optional[float] = None
        hand_torso_dist: Optional[float] = None
        if lw is not None and rw is not None:
            lw_arr = np.array(lw[:2], dtype=np.float64)
            rw_arr = np.array(rw[:2], dtype=np.float64)
            hand_spacing = float(np.linalg.norm(lw_arr - rw_arr))
            hand_spacings.append(hand_spacing)

            hands_mid = 0.5 * (lw_arr + rw_arr)
            sh_mid = _midpoint(p.get("l_shoulder"), p.get("r_shoulder"))
            hip_mid = _midpoint(p.get("l_hip"), p.get("r_hip"))
            torso_center = (
                0.5 * (sh_mid + hip_mid)
                if (sh_mid is not None and hip_mid is not None)
                else np.array([0.0, -0.5])
            )
            hand_torso_dist = float(np.linalg.norm(hands_mid - torso_center))
            hand_torso_dists.append(hand_torso_dist)

        ls = p.get("l_shoulder")
        rs = p.get("r_shoulder")
        if ls is not None and rs is not None:
            sw = abs(float(rs[0]) - float(ls[0]))
            if sw > 0.05:
                shoulder_widths.append(sw)

        puck = t.get("puck")
        if puck is not None and len(puck) >= 2:
            puck_xs[i] = float(puck[0])

        m: Dict[str, Any] = {}
        if pitch is not None:
            m["head_pitch_deg"] = round(pitch, 2)
        if head_down is not None:
            m["head_down"] = head_down
        if hand_spacing is not None:
            m["hand_spacing"] = round(hand_spacing, 3)
        if hand_torso_dist is not None:
            m["hand_torso_dist"] = round(hand_torso_dist, 3)
        if np.isfinite(puck_xs[i]):
            m["puck_x"] = round(float(puck_xs[i]), 4)
        per_frame.append(m)

    summary: Dict[str, Any] = {}
    if head_down_flags:
        look_up_count = sum(1 for flag in head_down_flags if not flag)
        summary["look_up_ratio"] = round(look_up_count / len(head_down_flags), 4)
    if hand_spacings:
        summary["avg_hand_spacing"] = round(float(np.mean(hand_spacings)), 3)
    if hand_torso_dists:
        summary["avg_hand_torso_dist"] = round(float(np.mean(hand_torso_dists)), 3)

    valid_puck = puck_xs[np.isfinite(puck_xs)]
    if len(valid_puck) >= 3:
        # Use 2nd-98th percentile to stay resilient against a single outlier tracking frame
        puck_range = float(np.percentile(valid_puck, 98) - np.percentile(valid_puck, 2))
        torso_width = float(np.median(shoulder_widths)) if shoulder_widths else 0.62
        summary["puck_zone_width"] = round(puck_range / max(torso_width, 0.2), 3)

    dribble_hz = compute_dribble_tempo_hz(puck_xs, fps=fps)
    if dribble_hz is not None:
        summary["dribble_hz"] = dribble_hz

    return {"per_frame": per_frame, "summary": summary}
