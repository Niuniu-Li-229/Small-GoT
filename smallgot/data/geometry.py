"""Coordinate helpers.

Conventions (verified, see docs/data_interface.md section 3):
  - all positions are in the ego(t) frame, metres
  - x points forward from the ego car, y points to the ego car's RIGHT
  - a pose is a 4x4 matrix "this frame -> world"
"""
import numpy as np


def x1_to_x2(pose1, pose2):
    """Transform from frame 1 to frame 2 (same convention as opencood.utils.transformation_utils.x1_to_x2)."""
    return np.linalg.inv(pose2) @ pose1


def transform_xy(T, xy):
    """Apply 4x4 transform T to (N, 2) points, assuming z = 0."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    pts = np.c_[xy, np.zeros(len(xy)), np.ones(len(xy))]
    return (pts @ T.T)[:, :2]


def transform_corners(T, corners):
    """Apply 4x4 transform T to (N, 8, 3) box corners."""
    c = corners.reshape(-1, 3)
    c = np.c_[c, np.ones(len(c))] @ T.T
    return c[:, :3].reshape(-1, 8, 3)


def yaw_of(T):
    """Heading angle (rad) of the frame described by transform T, measured in the target frame."""
    return float(np.arctan2(T[1, 0], T[0, 0]))


def corners_to_boxes(corners):
    """(N, 8, 3) corners -> (N, 7) boxes [x, y, z, l, w, h, yaw].

    Same corner order as opencood's corner_to_center (0-3 bottom, 4-7 top; 0-1 is a width edge,
    1-2 a length edge). Unlike opencood, yaw is computed from the AVERAGED direction vector
    instead of averaging four angles, which breaks near +-pi.
    """
    c = np.asarray(corners, dtype=np.float64).reshape(-1, 8, 3)
    if len(c) == 0:
        return np.zeros((0, 7), dtype=np.float32)
    xyz = c[:, [0, 3, 5, 6], :].mean(axis=1)
    h = np.abs(c[:, 4:, 2] - c[:, :4, 2]).mean(axis=1)
    edge = lambda a, b: np.linalg.norm(c[:, a, :2] - c[:, b, :2], axis=1)
    l = (edge(0, 3) + edge(2, 1) + edge(4, 7) + edge(5, 6)) / 4
    w = (edge(0, 1) + edge(2, 3) + edge(4, 5) + edge(6, 7)) / 4
    d = (c[:, 1, :2] - c[:, 2, :2]) + (c[:, 0, :2] - c[:, 3, :2]) + (c[:, 5, :2] - c[:, 6, :2]) + (c[:, 4, :2] - c[:, 7, :2])
    yaw = np.arctan2(d[:, 1], d[:, 0])
    return np.c_[xyz, l, w, h, yaw].astype(np.float32)
