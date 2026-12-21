"""End-to-end analysis pipeline orchestrator with Google Drive step caching."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .comparator import compare_with_pro, load_rules_yaml
from .cropper import SkaterCropper
from .io_utils import StepCache, get_video_metadata, load_json, save_json, trim_video
from .metrics.skating import compute_skating_metrics
from .metrics.stickhandling import compute_stickhandling_metrics
from .normalizer import normalize_sequence
from .point_tracker import StickPuckTracker
from .pose_tracker import PoseTracker


def assemble_analysis_result(
    clip_id: str,
    surface: str,
    technique: str,
    camera_angle: str,
    handedness: str,
    fps: float,
    pose_frames_px: List[Dict[str, Any]],
    track_frames_px: Optional[List[Dict[str, Any]]] = None,
    crop_frames: Optional[List[Dict[str, Any]]] = None,
    mirror_x: bool = False,
    pro_template: Optional[Dict[str, Any]] = None,
    rules_config: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize coordinates, calculate all metrics, synchronize with Pro, and emit schema JSON."""
    norm_result = normalize_sequence(
        pose_frames_px=pose_frames_px,
        track_frames_px=track_frames_px,
        mirror_x=mirror_x,
    )
    norm_frames = norm_result["frames"]

    skating_out = compute_skating_metrics(norm_frames, fps=fps)
    handling_out = compute_stickhandling_metrics(norm_frames, fps=fps)

    n = len(norm_frames)
    frames_json: List[Dict[str, Any]] = []
    for i in range(n):
        merged_metrics: Dict[str, Any] = {}
        merged_metrics.update(skating_out["per_frame"][i])
        merged_metrics.update(handling_out["per_frame"][i])

        crop_box = (
            crop_frames[i]["crop_box"]
            if crop_frames and i < len(crop_frames)
            else [0, 0, 0, 0]
        )

        frame_entry: Dict[str, Any] = {
            "t": round(i / fps, 4) if fps > 0 else 0.0,
            "crop_box": crop_box,
            "pose_norm": norm_frames[i]["pose_norm"],
            "tracks_norm": norm_frames[i]["tracks_norm"],
            "metrics": merged_metrics,
        }
        if pose_frames_px and i < len(pose_frames_px):
            frame_entry["pose_px"] = {
                k: [round(float(v[0]), 1), round(float(v[1]), 1)]
                for k, v in pose_frames_px[i].items()
            }
        if track_frames_px and i < len(track_frames_px) and track_frames_px[i]:
            frame_entry["tracks_px"] = {
                k: [round(float(v[0]), 1), round(float(v[1]), 1)]
                for k, v in track_frames_px[i].items()
            }
        frames_json.append(frame_entry)

    summary: Dict[str, Any] = {}
    summary.update(skating_out["summary"])
    summary.update(handling_out["summary"])

    meta: Dict[str, Any] = {
        "clip_id": clip_id,
        "surface": surface,
        "technique": technique,
        "camera_angle": camera_angle,
        "handedness": handedness,
        "fps": round(float(fps), 3),
        "frame_count": n,
        "scale_unit": "torso_length",
        "mirrored": mirror_x,
    }
    if extra_meta:
        meta.update(extra_meta)

    result: Dict[str, Any] = {
        "meta": meta,
        "frames": frames_json,
        "summary": summary,
    }

    if pro_template is not None or rules_config is not None:
        result["comparison"] = compare_with_pro(
            mine_frames=frames_json,
            mine_summary=summary,
            technique=technique,
            pro_template=pro_template,
            rules_config=rules_config,
        )

    return result


def run_full_pipeline(
    video_path: str | Path,
    output_dir: str | Path,
    clip_id: str,
    surface: str = "inline",
    technique: str = "stickhandling",
    camera_angle: str = "front",
    handedness: str = "right",
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    target_person_index: Optional[int] = None,
    initial_points: Optional[Dict[str, List[float]]] = None,
    pose_backend: str = "mediapipe",
    track_backend: str = "cotracker3",
    pro_template_path: Optional[str | Path] = None,
    rules_yaml_path: Optional[str | Path] = None,
    mirror_x: Optional[bool] = None,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Run Steps 1-5 on a video clip with Drive-safe intermediate caching."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = StepCache(output_dir / ".cache", clip_id=clip_id)

    # Step 0: Trim clip if requested
    working_video = Path(video_path)
    if start_sec > 0.0 or end_sec is not None:
        trimmed_path = cache.root / "trimmed.mp4"
        if not (use_cache and trimmed_path.is_file()):
            trim_video(video_path, trimmed_path, start_sec=start_sec, end_sec=end_sec)
        working_video = trimmed_path

    meta_vid = get_video_metadata(working_video)

    # Step 1: Skater Crop
    cropped_video_path = cache.root / "cropped.mp4"
    crop_data = cache.load("01_crop") if use_cache else None
    if crop_data is None or not cropped_video_path.is_file():
        cropper = SkaterCropper()
        crop_data = cropper.run(
            working_video,
            output_video_path=cropped_video_path,
            target_index=target_person_index,
        )
        cache.save("01_crop", crop_data)

    # Step 2: Pose Tracking
    pose_data = cache.load("02_pose") if use_cache else None
    if pose_data is None:
        pose_tracker = PoseTracker(backend=pose_backend)
        pose_data = pose_tracker.run(cropped_video_path, crop_data=crop_data)
        cache.save("02_pose", pose_data)

    # Step 3: Stick & Puck Tracking (optional if initial_points omitted)
    track_data = cache.load("03_tracks") if use_cache else None
    if track_data is None and initial_points:
        tracker = StickPuckTracker(backend=track_backend)
        track_data = tracker.run(
            working_video,
            initial_points=initial_points,
            crop_data=None,  # Run directly on trimmed video for full stick/puck reach
        )
        cache.save("03_tracks", track_data)

    # Step 4 & 5: Load pro template & rules, auto-mirror if handedness differs
    pro_template = load_json(pro_template_path) if pro_template_path else None
    rules_config = load_rules_yaml(rules_yaml_path) if rules_yaml_path else None

    if mirror_x is None:
        pro_hand = (
            pro_template.get("meta", {}).get("handedness")
            if pro_template
            else None
        )
        mirror_x = bool(pro_hand and pro_hand != handedness)

    result = assemble_analysis_result(
        clip_id=clip_id,
        surface=surface,
        technique=technique,
        camera_angle=camera_angle,
        handedness=handedness,
        fps=meta_vid.fps,
        pose_frames_px=pose_data["frames"],
        track_frames_px=track_data["frames"] if track_data else None,
        crop_frames=crop_data["frames"],
        mirror_x=mirror_x,
        pro_template=pro_template,
        rules_config=rules_config,
        extra_meta={
            "video_width": meta_vid.width,
            "video_height": meta_vid.height,
            "trim_start_sec": start_sec,
            "trim_end_sec": end_sec,
        },
    )

    out_json = output_dir / f"{clip_id}_analysis.json"
    save_json(out_json, result, indent=2)
    return result
