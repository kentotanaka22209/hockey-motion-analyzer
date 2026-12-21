"""Unit tests for hockey-motion-analyzer pipeline, metrics, DTW, and YAML rules."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.comparator import compare_with_pro, compute_dtw_alignment, load_rules_yaml
from src.cropper import backproject_point, select_target_detection, smooth_bboxes_ema
from src.metrics.skating import angle_from_vertical, angle_three_points, compute_skating_metrics
from src.metrics.stickhandling import (
    compute_dribble_tempo_hz,
    compute_stickhandling_metrics,
    estimate_head_pitch_deg,
)
from src.normalizer import normalize_sequence
from src.pipeline import assemble_analysis_result
from src.point_tracker import interpolate_occluded_tracks
from src.pose_tracker import interpolate_and_smooth_pose_sequence, kalman_smooth_1d

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_smooth_bboxes_ema_interpolates_and_clamps():
    raw = [
        [200, 100, 400, 500],
        None,
        [220, 110, 420, 510],
        [240, 120, 440, 520],
    ]
    crops = smooth_bboxes_ema(raw, frame_width=1280, frame_height=720, margin_ratio=0.25)
    assert len(crops) == 4
    for x1, y1, x2, y2 in crops:
        assert 0 <= x1 < x2 <= 1280
        assert 0 <= y1 < y2 <= 720


def test_select_target_and_backproject():
    dets = [[10, 10, 100, 200], [500, 200, 750, 600]]
    chosen = select_target_detection(dets, prev_box=None, frame_center=(640, 360))
    assert chosen == dets[1]
    bx, by = backproject_point(320.0, 320.0, {"crop_x": 100.0, "crop_y": 50.0, "scale": 2.0})
    assert math.isclose(bx, 260.0)
    assert math.isclose(by, 210.0)


def test_kalman_and_visibility_interpolation():
    # Missing middle frames (visibility < 0.5) should interpolate smoothly between 100 and 200
    raw_frames = []
    for i in range(11):
        val = 100.0 + 10.0 * i
        vis = 0.1 if i in (4, 5, 6) else 0.95
        noisy = val + (500.0 if vis < 0.5 else 0.0)
        raw_frames.append({"l_knee": (noisy, 200.0, vis)})

    smoothed = interpolate_and_smooth_pose_sequence(raw_frames, min_visibility=0.5, method="kalman")
    assert len(smoothed) == 11
    # Frame 5 true x is 150.0; outlier 650.0 must have been ignored & interpolated
    assert abs(smoothed[5]["l_knee"][0] - 150.0) < 5.0

    arr = np.linspace(0, 100, 25) + np.random.default_rng(0).normal(0, 3.0, 25)
    sm = kalman_smooth_1d(arr, process_var=0.05, measurement_var=2.0)
    assert np.std(np.diff(sm)) < np.std(np.diff(arr))


def test_occluded_track_interpolation():
    tracks = np.zeros((5, 1, 2), dtype=np.float64)
    tracks[:, 0, 0] = [0.0, 10.0, 999.0, 30.0, 40.0]
    vis = np.array([[1.0], [1.0], [0.0], [1.0], [1.0]])
    fixed = interpolate_occluded_tracks(tracks, vis)
    assert math.isclose(fixed[2, 0, 0], 20.0)


def test_normalizer_origin_scale_and_mirror():
    pose = [
        {
            "l_shoulder": [400.0, 200.0, 0.99],
            "r_shoulder": [600.0, 200.0, 0.99],
            "l_hip": [450.0, 400.0, 0.99],
            "r_hip": [550.0, 400.0, 0.99],
            "l_knee": [420.0, 550.0, 0.99],
            "r_knee": [580.0, 550.0, 0.99],
        }
    ]
    tracks = [{"puck": [700.0, 600.0, 0.99]}]

    # Torso length is 200px (shoulder y=200, hip y=400), hip_center = (500, 400)
    res = normalize_sequence(pose, tracks, mirror_x=False)
    p = res["frames"][0]["pose_norm"]
    t = res["frames"][0]["tracks_norm"]
    assert math.isclose(0.5 * (p["l_hip"][0] + p["r_hip"][0]), 0.0, abs_tol=1e-4)
    assert math.isclose(0.5 * (p["l_shoulder"][1] + p["r_shoulder"][1]), -1.0, abs_tol=1e-4)
    assert math.isclose(t["puck"][0], 1.0, abs_tol=1e-4)

    # Mirrored: X negated and l_* / r_* swapped
    res_m = normalize_sequence(pose, tracks, mirror_x=True)
    pm = res_m["frames"][0]["pose_norm"]
    tm = res_m["frames"][0]["tracks_norm"]
    assert math.isclose(tm["puck"][0], -1.0, abs_tol=1e-4)
    # Original l_knee was at dx=-80 -> mirrored becomes r_knee at +0.4
    assert math.isclose(pm["r_knee"][0], 0.4, abs_tol=1e-4)


def test_geometry_and_skating_metrics():
    assert math.isclose(angle_three_points([0, 0], [0, 1], [1, 1]), 90.0, abs_tol=1e-4)
    assert math.isclose(angle_from_vertical([0, 0], [1, -1]), 45.0, abs_tol=1e-4)

    frames = []
    for i in range(60):
        frames.append(
            {
                "pose_norm": {
                    "l_shoulder": [0.5, -0.866],
                    "r_shoulder": [0.5, -0.866],
                    "l_hip": [0.0, 0.0],
                    "r_hip": [0.0, 0.0],
                    "l_knee": [0.5, 0.5],
                    "r_knee": [0.5, 0.5],
                    "l_ankle": [0.0, 1.0],
                    "r_ankle": [0.0, 1.0],
                },
                "hip_center_raw": [500.0, 400.0 + 4.0 * math.sin(i * 0.3)],
                "torso_length_raw": 200.0,
            }
        )
    out = compute_skating_metrics(frames, fps=60.0)
    assert math.isclose(out["summary"]["avg_knee_angle"], 90.0, abs_tol=0.5)
    assert math.isclose(out["summary"]["avg_torso_lean_deg"], 30.0, abs_tol=0.5)
    assert out["summary"]["hip_vertical_std"] > 0.0


def test_stickhandling_metrics_dribble_and_head_pitch():
    fps = 60.0
    t = np.arange(240) / fps
    # 1.5 Hz sine wave -> 3.0 velocity reversals per second
    puck_x = 0.6 * np.sin(2.0 * np.pi * 1.5 * t)
    hz = compute_dribble_tempo_hz(puck_x, fps=fps)
    assert hz is not None
    assert 2.5 <= hz <= 3.5

    up_pitch = estimate_head_pitch_deg(
        {"l_ear": [-0.1, -1.3], "r_ear": [0.1, -1.3], "nose": [0.0, -1.28]}
    )
    down_pitch = estimate_head_pitch_deg(
        {"l_ear": [-0.1, -1.3], "r_ear": [0.1, -1.3], "nose": [0.0, -1.16]}
    )
    assert up_pitch is not None and down_pitch is not None
    assert up_pitch < 22.0 < down_pitch


def test_dtw_alignment_monotonic():
    t1 = np.linspace(0, 2 * np.pi, 80)
    t2 = np.linspace(0, 2 * np.pi, 100)
    seq1 = np.sin(t1).reshape(-1, 1)
    seq2 = np.sin(t2).reshape(-1, 1)
    align, dist = compute_dtw_alignment(seq1, seq2)
    assert len(align) == 80
    assert align[0] == 0
    assert align[-1] == 99
    assert all(align[i] <= align[i + 1] for i in range(len(align) - 1))
    assert dist < 0.2


@pytest.mark.parametrize(
    "json_rel",
    [
        "templates/pro/pro_handling_front_01.json",
        "templates/pro/pro_stride_side_01.json",
        "templates/pro/pro_crossover_front_01.json",
        "sample_data/demo_inline_handling.json",
        "sample_data/demo_inline_stride.json",
    ],
)
def test_generated_json_artifacts_match_schema(json_rel: str):
    data = json.loads((REPO_ROOT / json_rel).read_text(encoding="utf-8"))
    assert "meta" in data and "frames" in data and "summary" in data
    assert data["meta"]["scale_unit"] == "torso_length"
    assert len(data["frames"]) == data["meta"]["frame_count"]
    f0 = data["frames"][0]
    assert "t" in f0 and "pose_norm" in f0 and "metrics" in f0
    if json_rel.startswith("sample_data/"):
        assert "comparison" in data
        assert len(data["comparison"]["dtw_align_map"]) == len(data["frames"])
        assert len(data["comparison"]["diffs"]) >= 3


def test_yaml_configs_load_cleanly():
    for name in ("forward_stride.yaml", "crossover.yaml", "stickhandling.yaml"):
        cfg = load_rules_yaml(REPO_ROOT / "configs" / name)
        assert "technique" in cfg
        assert isinstance(cfg.get("checks"), dict) and len(cfg["checks"]) >= 4
