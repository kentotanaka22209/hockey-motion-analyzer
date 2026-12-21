"""Step 4b & 5c: DTW time synchronization and YAML rule-based comparison against Pro templates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml


def _extract_feature_matrix(
    frames: List[Dict[str, Any]],
    technique: str,
) -> np.ndarray:
    """Build a (T, D) normalized feature matrix for DTW phase alignment."""
    n = len(frames)
    if n == 0:
        return np.zeros((0, 1), dtype=np.float64)

    cols: List[np.ndarray] = []

    if technique == "stickhandling":
        puck_x = np.array(
            [
                float(f.get("tracks_norm", {}).get("puck", [np.nan, np.nan])[0])
                for f in frames
            ],
            dtype=np.float64,
        )
        if np.sum(np.isfinite(puck_x)) >= max(3, n // 4):
            cols.append(puck_x)

    # Always include primary knee angles (or hip/ankle motion) for robust alignment
    for key in ("l_knee_angle", "r_knee_angle", "torso_lean_deg"):
        arr = np.array(
            [float(f.get("metrics", {}).get(key, np.nan)) for f in frames],
            dtype=np.float64,
        )
        if np.sum(np.isfinite(arr)) >= max(3, n // 4):
            cols.append(arr)

    if not cols:
        return np.linspace(0.0, 1.0, n).reshape(n, 1)

    idx = np.arange(n)
    norm_cols: List[np.ndarray] = []
    for arr in cols:
        valid = np.isfinite(arr)
        filled = arr.copy()
        filled[~valid] = np.interp(idx[~valid], idx[valid], filled[valid])
        std = float(np.std(filled))
        if std > 1e-6:
            filled = (filled - float(np.mean(filled))) / std
        else:
            filled = np.zeros_like(filled)
        norm_cols.append(filled)

    return np.stack(norm_cols, axis=1)


def compute_dtw_alignment(
    mine_seq: np.ndarray,
    pro_seq: np.ndarray,
    window_ratio: float = 0.35,
) -> Tuple[List[int], float]:
    """Compute Dynamic Time Warping alignment mapping each mine_frame -> pro_frame.

    Uses a Sakoe-Chiba band constraint so alignment runs fast in O(N * band) even
    for 600-1200 frame clips (10-20s at 60fps).
    """
    n = len(mine_seq)
    m = len(pro_seq)
    if n == 0:
        return [], 0.0
    if m == 0:
        return [0] * n, 0.0

    # Ensure matching feature dimension
    d = min(mine_seq.shape[1], pro_seq.shape[1])
    A = mine_seq[:, :d]
    B = pro_seq[:, :d]

    band = max(abs(n - m) + 4, int(round(max(n, m) * window_ratio)))

    INF = 1e18
    dp = np.full((n + 1, m + 1), INF, dtype=np.float64)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        # Center of band in pro sequence corresponding to frame i
        j_center = int(round((i - 1) * (m - 1) / max(1, n - 1))) + 1
        j_start = max(1, j_center - band)
        j_end = min(m, j_center + band)
        a_vec = A[i - 1]
        for j in range(j_start, j_end + 1):
            cost = float(np.linalg.norm(a_vec - B[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    # Backtrack optimal warping path
    i, j = n, m
    if not np.isfinite(dp[n, m]):
        # Linear fallback if band was unexpectedly tight
        align = [int(round(k * (m - 1) / max(1, n - 1))) for k in range(n)]
        return align, 0.0

    path: List[Tuple[int, int]] = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        prev = [
            (dp[i - 1, j - 1], i - 1, j - 1),
            (dp[i - 1, j], i - 1, j),
            (dp[i, j - 1], i, j - 1),
        ]
        _, i, j = min(prev, key=lambda x: x[0])

    path.reverse()

    # Map each mine_frame -> median matched pro_frame
    buckets: List[List[int]] = [[] for _ in range(n)]
    for mi, pi in path:
        buckets[mi].append(pi)

    align_map: List[int] = []
    last_p = 0
    for mi in range(n):
        if buckets[mi]:
            last_p = int(round(float(np.median(buckets[mi]))))
        align_map.append(last_p)

    avg_distance = float(dp[n, m] / max(1, len(path)))
    return align_map, round(avg_distance, 4)


def _find_worst_frame(
    metric: str,
    mine_frames: List[Dict[str, Any]],
    pro_frames: Optional[List[Dict[str, Any]]],
    align_map: List[int],
    direction: str = "high",
) -> int:
    """Locate the most representative frame index for jumping from the feedback UI."""
    n = len(mine_frames)
    if n == 0:
        return 0

    if metric == "look_up_ratio":
        # Jump to the middle of the longest head_down streak
        best_start, best_len = 0, 0
        cur_start, cur_len = 0, 0
        for i, f in enumerate(mine_frames):
            if f.get("metrics", {}).get("head_down") is True:
                if cur_len == 0:
                    cur_start = i
                cur_len += 1
                if cur_len > best_len:
                    best_start, best_len = cur_start, cur_len
            else:
                cur_len = 0
        if best_len > 0:
            return best_start + best_len // 2
        return 0

    if metric == "avg_knee_angle":
        best_i = 0
        best_score = -1e18
        for i, f in enumerate(mine_frames):
            m = f.get("metrics", {})
            vals = [v for k in ("l_knee_angle", "r_knee_angle") if (v := m.get(k)) is not None]
            if not vals:
                continue
            mine_v = float(np.mean(vals))
            score = mine_v if direction == "high" else -mine_v
            if pro_frames and i < len(align_map):
                pm = pro_frames[align_map[i]].get("metrics", {})
                pvals = [v for k in ("l_knee_angle", "r_knee_angle") if (v := pm.get(k)) is not None]
                if pvals:
                    diff = mine_v - float(np.mean(pvals))
                    score = diff if direction == "high" else -diff
            if score > best_score:
                best_score = score
                best_i = i
        return best_i

    frame_key_map = {
        "avg_torso_lean_deg": "torso_lean_deg",
        "avg_shin_angle_deg": "shin_angle_deg",
        "avg_hand_spacing": "hand_spacing",
        "puck_zone_width": "puck_x",
    }
    fk = frame_key_map.get(metric)
    if fk:
        best_i = 0
        best_score = -1e18
        for i, f in enumerate(mine_frames):
            val = f.get("metrics", {}).get(fk)
            if val is None:
                continue
            v = abs(float(val)) if fk == "puck_x" else float(val)
            score = v if direction == "high" else -v
            if score > best_score:
                best_score = score
                best_i = i
        return best_i

    return n // 2


def evaluate_rules(
    mine_summary: Dict[str, Any],
    pro_summary: Optional[Dict[str, Any]],
    rules_config: Dict[str, Any],
    mine_frames: List[Dict[str, Any]],
    pro_frames: Optional[List[Dict[str, Any]]] = None,
    align_map: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate YAML rules against mine vs pro summary metrics and produce diagnostic diffs."""
    align_map = align_map or []
    pro_summary = pro_summary or {}
    checks = rules_config.get("checks", {})
    diffs: List[Dict[str, Any]] = []

    for metric, rule in checks.items():
        if metric not in mine_summary:
            continue
        mine_val = float(mine_summary[metric])
        pro_val = float(pro_summary[metric]) if metric in pro_summary else None
        mode = rule.get("compare_mode", "delta_from_pro")
        label = rule.get("label", metric)

        severity = "ok"
        message = rule.get("msg_ok", f"{label}は良好な範囲です")
        delta = round(mine_val - pro_val, 4) if pro_val is not None else 0.0
        direction = "high"

        if mode == "delta_from_pro" and pro_val is not None:
            warn_delta = float(rule.get("warn_delta_deg", rule.get("warn_delta", 10.0)))
            crit_delta = float(rule.get("crit_delta_deg", rule.get("crit_delta", warn_delta * 1.75)))
            abs_d = abs(delta)
            fmt = {
                "mine": mine_val,
                "pro": pro_val,
                "delta": abs_d,
                "signed_delta": delta,
                "mine_pct": mine_val * 100.0,
                "pro_pct": pro_val * 100.0,
            }
            if delta > warn_delta and rule.get("msg_high"):
                severity = "critical" if delta >= crit_delta else "warn"
                message = rule["msg_high"].format(**fmt)
                direction = "high"
            elif delta < -warn_delta and rule.get("msg_low"):
                severity = "critical" if -delta >= crit_delta else "warn"
                message = rule["msg_low"].format(**fmt)
                direction = "low"
            else:
                message = message.format(**fmt)

        elif mode == "min_threshold":
            min_val = float(rule.get("min_value", 0.0))
            crit_val = float(rule.get("crit_value", min_val * 0.8))
            delta = round(mine_val - min_val, 4)
            fmt = {
                "mine": mine_val,
                "target": min_val,
                "pro": pro_val if pro_val is not None else min_val,
                "mine_pct": mine_val * 100.0 if min_val <= 1.0 else mine_val,
                "target_pct": min_val * 100.0 if min_val <= 1.0 else min_val,
                "delta": abs(delta),
            }
            if mine_val < min_val:
                severity = "critical" if mine_val < crit_val else "warn"
                message = rule.get("msg_low", "{mine:.2f} (目標 {target:.2f} 以上)").format(**fmt)
                direction = "low"
            else:
                message = message.format(**fmt)

        elif mode == "max_threshold":
            max_val = float(rule.get("max_value", 1.0))
            crit_val = float(rule.get("crit_value", max_val * 1.5))
            delta = round(mine_val - max_val, 4)
            fmt = {
                "mine": mine_val,
                "target": max_val,
                "pro": pro_val if pro_val is not None else max_val,
                "delta": abs(delta),
            }
            if mine_val > max_val:
                severity = "critical" if mine_val > crit_val else "warn"
                message = rule.get("msg_high", "{mine:.3f} (上限 {target:.3f} 以下)").format(**fmt)
                direction = "high"
            else:
                message = message.format(**fmt)

        elif mode == "ratio_to_pro" and pro_val is not None and abs(pro_val) > 1e-6:
            ratio = mine_val / pro_val
            min_ratio = float(rule.get("min_ratio", 0.80))
            max_ratio = rule.get("max_ratio")
            fmt = {
                "mine": mine_val,
                "pro": pro_val,
                "ratio_pct": ratio * 100.0,
                "delta": abs(delta),
            }
            if ratio < min_ratio:
                severity = "critical" if ratio < (min_ratio - 0.15) else "warn"
                message = rule.get("msg_low", "プロの{ratio_pct:.0f}%").format(**fmt)
                direction = "low"
            elif max_ratio is not None and ratio > float(max_ratio):
                severity = "warn"
                message = rule.get("msg_high", "プロの{ratio_pct:.0f}%").format(**fmt)
                direction = "high"
            else:
                message = message.format(**fmt)

        worst_frame = _find_worst_frame(
            metric,
            mine_frames=mine_frames,
            pro_frames=pro_frames,
            align_map=align_map,
            direction=direction,
        )

        diffs.append(
            {
                "metric": metric,
                "label": label,
                "mine": round(mine_val, 4),
                "pro": round(pro_val, 4) if pro_val is not None else None,
                "delta": round(delta, 4),
                "severity": severity,
                "message": message,
                "worst_frame": int(worst_frame),
            }
        )

    # Sort critical -> warn -> ok for immediate coaching focus
    order = {"critical": 0, "warn": 1, "ok": 2}
    diffs.sort(key=lambda d: order.get(d["severity"], 3))
    return diffs


def load_rules_yaml(config_path: str | Path) -> Dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def compare_with_pro(
    mine_frames: List[Dict[str, Any]],
    mine_summary: Dict[str, Any],
    technique: str,
    pro_template: Optional[Dict[str, Any]] = None,
    rules_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run DTW temporal synchronization and rule-based coaching comparison."""
    pro_frames = pro_template.get("frames", []) if pro_template else []
    pro_summary = pro_template.get("summary", {}) if pro_template else {}
    pro_id = (
        pro_template.get("meta", {}).get("clip_id", "unknown_pro")
        if pro_template
        else None
    )

    if pro_frames:
        mine_feat = _extract_feature_matrix(mine_frames, technique=technique)
        pro_feat = _extract_feature_matrix(pro_frames, technique=technique)
        align_map, dtw_dist = compute_dtw_alignment(mine_feat, pro_feat)
    else:
        align_map, dtw_dist = list(range(len(mine_frames))), 0.0

    diffs = (
        evaluate_rules(
            mine_summary=mine_summary,
            pro_summary=pro_summary,
            rules_config=rules_config,
            mine_frames=mine_frames,
            pro_frames=pro_frames,
            align_map=align_map,
        )
        if rules_config
        else []
    )

    return {
        "pro_template_id": pro_id,
        "dtw_align_map": align_map,
        "dtw_distance": dtw_dist,
        "diffs": diffs,
    }
