"""Tests for landmark normalization, invariance, and finger joint angle calculations."""

from __future__ import annotations

import numpy as np

from app.ai.feature_extractor import FeatureExtractor, compute_joint_angle_deg, normalize_landmarks
from tests.synthetic_landmarks import make_detection, make_pose_landmarks


def test_joint_angle_geometry():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    c_90 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    c_180 = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    assert abs(compute_joint_angle_deg(a, b, c_90) - 90.0) < 1e-3
    assert abs(compute_joint_angle_deg(a, b, c_180) - 180.0) < 1e-3


def test_translation_scale_and_left_right_invariance():
    pts_base = make_pose_landmarks("open_palm", offset_x=0.0, offset_y=0.0, scale=1.0)
    pts_shifted = make_pose_landmarks("open_palm", offset_x=0.18, offset_y=-0.22, scale=0.6)

    norm_base, _, _ = normalize_landmarks(pts_base, "Right")
    norm_shifted, _, _ = normalize_landmarks(pts_shifted, "Right")
    assert np.allclose(norm_base, norm_shifted, atol=1e-4)

    # Left hand mirrored should yield canonical right-hand X coords
    det_left = make_detection("thumb_tucked", handedness="Left")
    det_right = make_detection("thumb_tucked", handedness="Right")
    extractor = FeatureExtractor()
    f_left = extractor.extract(1, det_left, 0.1)
    f_right = extractor.extract(2, det_right, 0.1)
    assert np.allclose(f_left.normalized_coords[:, :2], f_right.normalized_coords[:, :2], atol=1e-4)
    assert abs(f_left.thumb_tuck_ratio - f_right.thumb_tuck_ratio) < 1e-4


def test_feature_vector_dimensions_and_angles():
    extractor = FeatureExtractor()
    det_open = make_detection("open_palm")
    det_closed = make_detection("fingers_closed_sfh")
    f_open = extractor.extract(1, det_open, 1.0)
    f_closed = extractor.extract(1, det_closed, 1.2)

    assert f_open.to_feature_vector().shape == (86,)
    # Index PIP angle should be ~180 when open and noticeably smaller when curled
    assert f_open.joint_angles_deg[4] > 150.0
    assert f_closed.joint_angles_deg[4] < 115.0
