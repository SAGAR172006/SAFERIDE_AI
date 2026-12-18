"""Deterministic 21-point hand landmark generators for unit & integration tests only."""

from __future__ import annotations

import numpy as np

from app.core.types import RawHandDetection


def make_pose_landmarks(pose: str, offset_x: float = 0.0, offset_y: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """
    Create anatomically consistent 21x3 right-hand landmarks in [0, 1] image coords.
    Wrist at (0.5, 0.75) by default; palm_scale (~||p9 - p0||) = 0.20 * scale.
    """
    pts = np.zeros((21, 3), dtype=np.float32)
    s = 0.20 * scale
    cx, cy = 0.5 + offset_x, 0.75 + offset_y

    # Wrist (0)
    pts[0] = [cx, cy, 0.0]
    # Thumb base CMC(1), MCP(2)
    pts[1] = [cx - 0.35 * s, cy - 0.25 * s, -0.01 * scale]
    pts[2] = [cx - 0.55 * s, cy - 0.55 * s, -0.02 * scale]

    # Finger MCPs: Index(5), Middle(9), Ring(13), Pinky(17)
    pts[5] = [cx - 0.35 * s, cy - 0.95 * s, 0.0]
    pts[9] = [cx, cy - 1.00 * s, 0.0]
    pts[13] = [cx + 0.32 * s, cy - 0.92 * s, 0.0]
    pts[17] = [cx + 0.60 * s, cy - 0.80 * s, 0.0]

    def set_extended(mcp_idx: int, dx: float = 0.0) -> None:
        mx, my, mz = pts[mcp_idx]
        pts[mcp_idx + 1] = [mx + dx * 0.2, my - 0.35 * s, mz]
        pts[mcp_idx + 2] = [mx + dx * 0.3, my - 0.65 * s, mz]
        pts[mcp_idx + 3] = [mx + dx * 0.4, my - 0.95 * s, mz]

    def set_curled(mcp_idx: int) -> None:
        mx, my, mz = pts[mcp_idx]
        pts[mcp_idx + 1] = [mx, my - 0.12 * s, mz - 0.03]
        pts[mcp_idx + 2] = [mx, my + 0.16 * s, mz - 0.05]
        pts[mcp_idx + 3] = [mx, my + 0.32 * s, mz - 0.02]

    # Default thumb open outward
    pts[3] = [cx - 0.75 * s, cy - 0.80 * s, -0.02 * scale]
    pts[4] = [cx - 0.92 * s, cy - 1.05 * s, -0.03 * scale]

    if pose == "open_palm":
        for idx in (5, 9, 13, 17):
            set_extended(idx)
    elif pose == "thumb_tucked":
        for idx in (5, 9, 13, 17):
            set_extended(idx)
        # Thumb tucked across palm toward pinky/ring MCP
        pts[3] = [cx - 0.15 * s, cy - 0.60 * s, -0.03]
        pts[4] = [cx + 0.38 * s, cy - 0.65 * s, -0.04]
    elif pose == "fingers_closed_sfh":
        for idx in (5, 9, 13, 17):
            set_curled(idx)
        pts[3] = [cx - 0.15 * s, cy - 0.60 * s, -0.01]
        pts[4] = [cx + 0.38 * s, cy - 0.65 * s, 0.02]
    elif pose == "closed_fist_outside":
        for idx in (5, 9, 13, 17):
            set_curled(idx)
        # Thumb resting outside near index PIP (untucked)
        pts[3] = [cx - 0.50 * s, cy - 0.85 * s, -0.03]
        pts[4] = [cx - 0.30 * s, cy - 0.95 * s, -0.04]
    elif pose == "thumbs_up":
        for idx in (5, 9, 13, 17):
            set_curled(idx)
        pts[3] = [cx - 0.45 * s, cy - 1.05 * s, -0.02]
        pts[4] = [cx - 0.42 * s, cy - 1.45 * s, -0.03]
    elif pose == "victory":
        set_extended(5, dx=-0.12 * s)
        set_extended(9, dx=0.12 * s)
        set_curled(13)
        set_curled(17)
    elif pose == "pointing":
        set_extended(5)
        for idx in (9, 13, 17):
            set_curled(idx)
    else:
        raise ValueError(f"Unknown test pose: {pose}")

    return pts


def make_detection(
    pose: str,
    handedness: str = "Right",
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    scale: float = 1.0,
    quality: float = 0.92,
) -> RawHandDetection:
    pts = make_pose_landmarks(pose, offset_x=offset_x, offset_y=offset_y, scale=scale)
    if handedness == "Left":
        pts[:, 0] = 1.0 - pts[:, 0]
    xmin, xmax = float(pts[:, 0].min()), float(pts[:, 0].max())
    ymin, ymax = float(pts[:, 1].min()), float(pts[:, 1].max())
    return RawHandDetection(
        landmarks_norm=pts,
        world_landmarks=(pts - pts[0]) * 0.5,
        handedness=handedness,
        handedness_score=0.95,
        presence_score=0.95,
        bbox_norm=(xmin, ymin, xmax, ymax),
        quality_score=quality,
    )
