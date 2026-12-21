"""Step 5a: Skating biomechanics metrics (forward stride, crossover, edgework)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import find_peaks


def angle_three_points(
    a: Optional[Sequence[float]],
    b: Optional[Sequence[float]],
    c: Optional[Sequence[float]],
) -> Optional[float]:
    """Compute the interior angle (degrees) at vertex b formed by segments b->a and b->c."""
    if a is None or b is None or c is None:
        return None
    va = np.array(a[:2], dtype=np.float64) - np.array(b[:2], dtype=np.float64)
    vc = np.array(c[:2], dtype=np.float64) - np.array(b[:2], dtype=np.float64)
    na = float(np.linalg.norm(va))
    nc = float(np.linalg.norm(vc))
    if na < 1e-6 or nc < 1e-6:
        return None
    cos_val = float(np.clip(np.dot(va, vc) / (na * nc), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def angle_from_vertical(
    origin: Optional[Sequence[float]],
    target: Optional[Sequence[float]],
) -> Optional[float]:
    """Compute angle (degrees) between upward vertical (0, -1) and vector origin -> target.

    In image/normalized coordinates, Y points downward, so upright vertical is (0, -1).
    """
    if origin is None or target is None:
        return None
    vec = np.array(target[:2], dtype=np.float64) - np.array(origin[:2], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    up = np.array([0.0, -1.0], dtype=np.float64)
    cos_val = float(np.clip(np.dot(vec, up) / norm, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _midpoint(p1: Optional[Sequence[float]], p2: Optional[Sequence[float]]) -> Optional[List[float]]:
    if p1 is not None and p2 is not None:
        return [0.5 * (float(p1[0]) + float(p2[0])), 0.5 * (float(p1[1]) + float(p2[1]))]
    if p1 is not None:
        return [float(p1[0]), float(p1[1])]
    if p2 is not None:
        return [float(p2[0]), float(p2[1])]
    return None


def _compute_stride_symmetry(
    l_ext: np.ndarray,
    r_ext: np.ndarray,
    fps: float,
) -> Optional[float]:
    """Compute left/right stride symmetry percentage (100% = perfectly symmetric).

    Combines maximum extension distance ratio and stride cycle period ratio (when peaks exist).
    """
    l_valid = l_ext[np.isfinite(l_ext)]
    r_valid = r_ext[np.isfinite(r_ext)]
    if len(l_valid) < 5 or len(r_valid) < 5:
        return None

    # Use 95th percentile as robust maximum extension
    l_max = float(np.percentile(l_valid, 95))
    r_max = float(np.percentile(r_valid, 95))
    denom = max(l_max, r_max)
    if denom < 1e-6:
        return None
    dist_sym = min(l_max, r_max) / denom * 100.0

    # Also check cycle period symmetry if multiple stride peaks are present
    min_dist = max(4, int(round(fps * 0.25)))
    l_peaks, _ = find_peaks(l_ext, distance=min_dist, prominence=0.05)
    r_peaks, _ = find_peaks(r_ext, distance=min_dist, prominence=0.05)

    if len(l_peaks) >= 2 and len(r_peaks) >= 2:
        l_period = float(np.mean(np.diff(l_peaks)))
        r_period = float(np.mean(np.diff(r_peaks)))
        p_denom = max(l_period, r_period)
        period_sym = (min(l_period, r_period) / p_denom * 100.0) if p_denom > 0 else 100.0
        return round(0.6 * dist_sym + 0.4 * period_sym, 2)

    return round(dist_sym, 2)


def compute_skating_metrics(
    norm_frames: List[Dict[str, Any]],
    fps: float = 60.0,
) -> Dict[str, Any]:
    """Compute per-frame and summary skating biomechanics metrics.

    Metrics implemented (per design spec):
    1. Knee flexion angle (L/R): interior angle of hip - knee - ankle (deg).
    2. Torso forward lean (hip hinge): angle between vertical and hip_center -> shoulder_center (deg).
    3. Center-of-mass vertical bounce (hopping): std of raw hip_center.y / mean torso_length.
    4. Stride L/R symmetry (%): ratio of L/R ankle max extension distance & cycle period.
    5. Shin tilt (edge angle approximation): angle between vertical and ankle -> knee (deg).
    """
    n = len(norm_frames)
    per_frame: List[Dict[str, Any]] = []

    l_knees: List[float] = []
    r_knees: List[float] = []
    torso_leans: List[float] = []
    l_shins: List[float] = []
    r_shins: List[float] = []
    l_ext_arr = np.full(n, np.nan, dtype=np.float64)
    r_ext_arr = np.full(n, np.nan, dtype=np.float64)
    hip_ys: List[float] = []
    torso_lens: List[float] = []

    for i, f in enumerate(norm_frames):
        p = f.get("pose_norm", {})

        l_knee = angle_three_points(p.get("l_hip"), p.get("l_knee"), p.get("l_ankle"))
        r_knee = angle_three_points(p.get("r_hip"), p.get("r_knee"), p.get("r_ankle"))

        hip_c = _midpoint(p.get("l_hip"), p.get("r_hip")) or [0.0, 0.0]
        sh_c = _midpoint(p.get("l_shoulder"), p.get("r_shoulder"))
        torso_lean = angle_from_vertical(hip_c, sh_c)

        l_shin = angle_from_vertical(p.get("l_ankle"), p.get("l_knee"))
        r_shin = angle_from_vertical(p.get("r_ankle"), p.get("r_knee"))

        # Ankle extension distance from hip_center in torso_length units
        if p.get("l_ankle") is not None:
            l_ext_arr[i] = float(np.linalg.norm(np.array(p["l_ankle"]) - np.array(hip_c)))
        if p.get("r_ankle") is not None:
            r_ext_arr[i] = float(np.linalg.norm(np.array(p["r_ankle"]) - np.array(hip_c)))

        if l_knee is not None:
            l_knees.append(l_knee)
        if r_knee is not None:
            r_knees.append(r_knee)
        if torso_lean is not None:
            torso_leans.append(torso_lean)
        if l_shin is not None:
            l_shins.append(l_shin)
        if r_shin is not None:
            r_shins.append(r_shin)

        hc_raw = f.get("hip_center_raw")
        tl_raw = f.get("torso_length_raw")
        if hc_raw is not None and tl_raw is not None and tl_raw > 1.0:
            hip_ys.append(float(hc_raw[1]))
            torso_lens.append(float(tl_raw))

        m: Dict[str, Any] = {}
        if l_knee is not None:
            m["l_knee_angle"] = round(l_knee, 2)
        if r_knee is not None:
            m["r_knee_angle"] = round(r_knee, 2)
        if torso_lean is not None:
            m["torso_lean_deg"] = round(torso_lean, 2)
        if l_shin is not None:
            m["l_shin_angle_deg"] = round(l_shin, 2)
        if r_shin is not None:
            m["r_shin_angle_deg"] = round(r_shin, 2)
        if l_shin is not None and r_shin is not None:
            m["shin_angle_deg"] = round(0.5 * (l_shin + r_shin), 2)
        if np.isfinite(l_ext_arr[i]):
            m["l_ankle_ext"] = round(float(l_ext_arr[i]), 3)
        if np.isfinite(r_ext_arr[i]):
            m["r_ankle_ext"] = round(float(r_ext_arr[i]), 3)
        per_frame.append(m)

    # Center of mass vertical bounce (std of linearly detrended hip_center.y / mean torso_length)
    hip_vertical_std: Optional[float] = None
    if len(hip_ys) >= 3 and len(torso_lens) >= 3:
        y_arr = np.array(hip_ys, dtype=np.float64)
        mean_tl = float(np.mean(torso_lens))
        # Detrend slow camera tilt / skating toward/away from camera to isolate vertical hopping
        t_lin = np.arange(len(y_arr), dtype=np.float64)
        slope, intercept = np.polyfit(t_lin, y_arr, 1)
        detrended = y_arr - (slope * t_lin + intercept)
        hip_vertical_std = round(float(np.std(detrended) / max(mean_tl, 1e-6)), 4)

    all_knees = l_knees + r_knees
    all_shins = l_shins + r_shins

    summary: Dict[str, Any] = {}
    if all_knees:
        summary["avg_knee_angle"] = round(float(np.mean(all_knees)), 2)
    if l_knees:
        summary["l_knee_angle_avg"] = round(float(np.mean(l_knees)), 2)
    if r_knees:
        summary["r_knee_angle_avg"] = round(float(np.mean(r_knees)), 2)
    if torso_leans:
        summary["avg_torso_lean_deg"] = round(float(np.mean(torso_leans)), 2)
    if hip_vertical_std is not None:
        summary["hip_vertical_std"] = hip_vertical_std
    sym = _compute_stride_symmetry(l_ext_arr, r_ext_arr, fps=fps)
    if sym is not None:
        summary["stride_symmetry_pct"] = sym
    if all_shins:
        summary["avg_shin_angle_deg"] = round(float(np.mean(all_shins)), 2)
        summary["max_shin_angle_deg"] = round(float(np.percentile(all_shins, 95)), 2)

    return {"per_frame": per_frame, "summary": summary}
