"""Step 3: Stick & puck point tracking using CoTracker3 (with Lucas-Kanade fallback for CPU/debug)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Standard 5 tracking points specified in the design document
TRACK_POINT_LABELS: List[str] = [
    "stick_top",
    "stick_mid",
    "blade_heel",
    "blade_toe",
    "puck",
]


def build_colab_point_picker_html(
    first_frame_rgb: np.ndarray,
    labels: Optional[List[str]] = None,
) -> str:
    """Return a self-contained HTML snippet for Colab to click-select up to 5 initial points.

    Displays the first frame in an interactive canvas and outputs a ready-to-paste Python dict
    (and registers values via google.colab.kernel.invokeFunction when available).
    """
    import base64
    from io import BytesIO
    from PIL import Image

    labels = labels or list(TRACK_POINT_LABELS)
    img = Image.fromarray(first_frame_rgb.astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    h, w = first_frame_rgb.shape[:2]
    labels_js = repr(labels)

    return f"""
<div id="hma-picker" style="font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;padding:14px;border-radius:10px;max-width:960px;">
  <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
    <div>
      <strong style="color:#38bdf8;">初期トラッキング点クリック指定</strong>
      <span id="hma-status" style="margin-left:10px;font-size:13px;color:#fbbf24;">次の点をクリック: {labels[0]}</span>
    </div>
    <div style="display:flex;gap:6px;">
      <button id="hma-skip" style="background:#334155;color:#fff;border:none;padding:5px 10px;border-radius:6px;cursor:pointer;">この点をスキップ</button>
      <button id="hma-undo" style="background:#334155;color:#fff;border:none;padding:5px 10px;border-radius:6px;cursor:pointer;">1つ戻す</button>
      <button id="hma-reset" style="background:#7f1d1d;color:#fff;border:none;padding:5px 10px;border-radius:6px;cursor:pointer;">リセット</button>
    </div>
  </div>
  <canvas id="hma-canvas" width="{w}" height="{h}" style="max-width:100%;height:auto;border:1px solid #334155;border-radius:6px;cursor:crosshair;display:block;"></canvas>
  <pre id="hma-output" style="margin-top:10px;padding:10px;background:#020617;border-radius:6px;font-size:12px;color:#4ade80;overflow-x:auto;">INITIAL_POINTS = {{}}</pre>
</div>
<script>
(() => {{
  const labels = {labels_js};
  const colors = ["#38bdf8","#818cf8","#f59e0b","#fb7185","#4ade80"];
  const canvas = document.getElementById("hma-canvas");
  const ctx = canvas.getContext("2d");
  const statusEl = document.getElementById("hma-status");
  const outEl = document.getElementById("hma-output");
  const img = new Image();
  let step = 0;
  const pts = {{}};

  function syncOutput() {{
    const lines = Object.entries(pts).map(([k, v]) => `    "${{k}}": [${{v[0]}}, ${{v[1]}}],`);
    outEl.textContent = "INITIAL_POINTS = {{\\n" + lines.join("\\n") + "\\n}}";
    if (step < labels.length) {{
      statusEl.textContent = `次の点をクリック (${{step + 1}}/${{labels.length}}): ${{labels[step]}}`;
    }} else {{
      statusEl.textContent = "完了！下の INITIAL_POINTS を次のセルにコピーするか自動連携を利用してください。";
    }}
    if (window.google && google.colab && google.colab.kernel) {{
      google.colab.kernel.invokeFunction("hma.set_initial_points", [pts], {{}}).catch(() => {{}});
    }}
  }}

  function redraw() {{
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    labels.forEach((lbl, idx) => {{
      const p = pts[lbl];
      if (!p) return;
      ctx.beginPath();
      ctx.arc(p[0], p[1], Math.max(6, canvas.width * 0.008), 0, Math.PI * 2);
      ctx.fillStyle = colors[idx % colors.length];
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#020617";
      ctx.stroke();
      ctx.font = "bold 16px system-ui";
      ctx.fillStyle = "#ffffff";
      ctx.fillText(lbl, p[0] + 10, p[1] - 8);
    }});
  }}

  img.onload = () => {{ redraw(); syncOutput(); }};
  img.src = "data:image/jpeg;base64,{b64}";

  canvas.addEventListener("click", (e) => {{
    if (step >= labels.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = Math.round((e.clientX - rect.left) * (canvas.width / rect.width));
    const y = Math.round((e.clientY - rect.top) * (canvas.height / rect.height));
    pts[labels[step]] = [x, y];
    step++;
    redraw();
    syncOutput();
  }});

  document.getElementById("hma-skip").onclick = () => {{
    if (step < labels.length) {{ step++; syncOutput(); }}
  }};
  document.getElementById("hma-undo").onclick = () => {{
    if (step > 0) {{ step--; delete pts[labels[step]]; redraw(); syncOutput(); }}
  }};
  document.getElementById("hma-reset").onclick = () => {{
    step = 0;
    Object.keys(pts).forEach(k => delete pts[k]);
    redraw();
    syncOutput();
  }};
}})();
</script>
"""


def interpolate_occluded_tracks(
    tracks_xy: np.ndarray,
    visibility: np.ndarray,
) -> np.ndarray:
    """Linearly fill short occlusions where visibility == 0."""
    # tracks_xy: (T, N, 2), visibility: (T, N)
    T, N, _ = tracks_xy.shape
    out = tracks_xy.astype(np.float64).copy()
    t_idx = np.arange(T)
    for n in range(N):
        vis = visibility[:, n] > 0.5
        if np.any(vis) and not np.all(vis):
            out[~vis, n, 0] = np.interp(t_idx[~vis], t_idx[vis], out[vis, n, 0])
            out[~vis, n, 1] = np.interp(t_idx[~vis], t_idx[vis], out[vis, n, 1])
    return out


class StickPuckTracker:
    """Track up to 5 stick/puck points across a clip using CoTracker3 on GPU."""

    def __init__(
        self,
        backend: str = "cotracker3",
        model_variant: str = "cotracker3_offline",
        device: Optional[str] = None,
        max_chunk_frames: int = 300,
    ) -> None:
        self.backend = backend
        self.model_variant = model_variant
        self.device = device
        self.max_chunk_frames = max_chunk_frames
        self._model = None

    def _load_video_rgb(self, video_path: str | Path) -> Tuple[np.ndarray, float]:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        frames: List[np.ndarray] = []
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        if not frames:
            raise RuntimeError(f"Video contains no frames: {video_path}")
        return np.stack(frames, axis=0), fps

    def _run_cotracker3(
        self,
        video_rgb: np.ndarray,
        points_xy: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run CoTracker3 via torch.hub ('facebookresearch/co-tracker')."""
        import torch

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self._model is None:
            self._model = torch.hub.load(
                "facebookresearch/co-tracker",
                self.model_variant,
            ).to(device)
            self._model.eval()

        # Process in chunks if clip exceeds max_chunk_frames to stay within Colab T4 VRAM
        T = video_rgb.shape[0]
        N = points_xy.shape[0]
        all_tracks = np.zeros((T, N, 2), dtype=np.float32)
        all_vis = np.zeros((T, N), dtype=np.float32)

        curr_points = points_xy.astype(np.float32).copy()
        start = 0
        while start < T:
            end = min(T, start + self.max_chunk_frames)
            chunk = video_rgb[start:end]
            video_tensor = (
                torch.from_numpy(chunk)
                .permute(0, 3, 1, 2)
                .unsqueeze(0)
                .float()
                .to(device)
            )
            # Queries shape: (1, N, 3) with [t=0, x, y]
            queries = np.concatenate(
                [np.zeros((N, 1), dtype=np.float32), curr_points], axis=1
            )
            queries_tensor = torch.from_numpy(queries).unsqueeze(0).to(device)

            with torch.no_grad():
                pred_tracks, pred_visibility = self._model(
                    video_tensor, queries=queries_tensor
                )

            chunk_tracks = pred_tracks[0].detach().cpu().numpy()  # (Tc, N, 2)
            chunk_vis = pred_visibility[0].detach().cpu().numpy().astype(np.float32)  # (Tc, N)
            if chunk_vis.ndim == 3:
                chunk_vis = chunk_vis[..., 0]

            all_tracks[start:end] = chunk_tracks
            all_vis[start:end] = chunk_vis

            # Carry last positions as seed for next chunk (with 1-frame overlap if continuing)
            curr_points = chunk_tracks[-1].copy()
            start = end

            del video_tensor, queries_tensor, pred_tracks, pred_visibility
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

        return all_tracks, all_vis

    def _run_optical_flow_fallback(
        self,
        video_rgb: np.ndarray,
        points_xy: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Lightweight Pyramidal Lucas-Kanade optical flow fallback for CPU testing."""
        import cv2

        T = video_rgb.shape[0]
        N = points_xy.shape[0]
        tracks = np.zeros((T, N, 2), dtype=np.float32)
        vis = np.zeros((T, N), dtype=np.float32)

        prev_gray = cv2.cvtColor(video_rgb[0], cv2.COLOR_RGB2GRAY)
        p0 = points_xy.reshape(-1, 1, 2).astype(np.float32)
        tracks[0] = points_xy
        vis[0] = 1.0

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        for t in range(1, T):
            gray = cv2.cvtColor(video_rgb[t], cv2.COLOR_RGB2GRAY)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk_params)
            if p1 is not None and st is not None:
                status = st.reshape(-1)
                for n in range(N):
                    if status[n] == 1:
                        tracks[t, n] = p1[n, 0]
                        vis[t, n] = 1.0
                    else:
                        tracks[t, n] = tracks[t - 1, n]
                        vis[t, n] = 0.0
                p0 = tracks[t].reshape(-1, 1, 2).astype(np.float32)
            else:
                tracks[t] = tracks[t - 1]
                vis[t] = 0.0
            prev_gray = gray

        return tracks, vis

    def run(
        self,
        video_path: str | Path,
        initial_points: Dict[str, List[float]],
        crop_data: Optional[Dict[str, Any]] = None,
        points_in_cropped_coords: bool = False,
    ) -> Dict[str, Any]:
        """Track the specified initial_points (in pixel coords) over the clip.

        Args:
            video_path: path to video (cropped or original).
            initial_points: mapping e.g. {"stick_top": [x, y], "puck": [x, y]}.
            crop_data: optional cropper output if tracking on cropped video and mapping back.
            points_in_cropped_coords: True if initial_points are already in video_path's coords.
        """
        if not initial_points:
            return {"backend": self.backend, "fps": 60.0, "frame_count": 0, "frames": []}

        video_rgb, fps = self._load_video_rgb(video_path)
        names = list(initial_points.keys())
        pts = np.array([initial_points[k] for k in names], dtype=np.float32)

        # If initial_points were picked on original video but tracking runs on cropped video:
        if crop_data is not None and crop_data.get("frames") and not points_in_cropped_coords:
            cf0 = crop_data["frames"][0]
            scale0 = float(cf0.get("scale", 1.0)) or 1.0
            pts[:, 0] = (pts[:, 0] - float(cf0.get("crop_x", 0.0))) * scale0
            pts[:, 1] = (pts[:, 1] - float(cf0.get("crop_y", 0.0))) * scale0

        if self.backend == "cotracker3":
            tracks_xy, vis = self._run_cotracker3(video_rgb, pts)
        else:
            tracks_xy, vis = self._run_optical_flow_fallback(video_rgb, pts)

        tracks_xy = interpolate_occluded_tracks(tracks_xy, vis)

        # Reverse-project back to source video pixel space if crop_data was supplied
        if crop_data is not None and crop_data.get("frames"):
            crop_frames = crop_data["frames"]
            for t in range(min(len(tracks_xy), len(crop_frames))):
                cf = crop_frames[t]
                scale = float(cf.get("scale", 1.0)) or 1.0
                cx = float(cf.get("crop_x", 0.0))
                cy = float(cf.get("crop_y", 0.0))
                tracks_xy[t, :, 0] = cx + tracks_xy[t, :, 0] / scale
                tracks_xy[t, :, 1] = cy + tracks_xy[t, :, 1] / scale

        frames_out: List[Dict[str, List[float]]] = []
        for t in range(tracks_xy.shape[0]):
            fdict: Dict[str, List[float]] = {}
            for i, name in enumerate(names):
                fdict[name] = [
                    round(float(tracks_xy[t, i, 0]), 3),
                    round(float(tracks_xy[t, i, 1]), 3),
                    round(float(vis[t, i]), 3),
                ]
            frames_out.append(fdict)

        return {
            "backend": self.backend,
            "fps": fps,
            "frame_count": len(frames_out),
            "labels": names,
            "frames": frames_out,
        }
