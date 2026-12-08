"""Sizes of the model inputs and answers (see docs/data_interface.md sections 4 and 6)."""

from smallgot.data import N_MAX  # detections per frame slot after padding

NUM_FRAMES = 2  # detection slots: 0 = t-1, 1 = t
CURRENT = 1  # slot index of frame t (per-detection labels refer to this slot)
NUM_WAYPOINTS = 6  # Q9: 0.5 s ... 3.0 s
FRAMES_PER_WAYPOINT = 5  # 10 Hz frames; the t-1 slot is one frame (0.1 s) back
MAX_OBJ = 3  # objects per answer (paper "sm3")
MATCH_DIST = 2.0  # metres; detection <-> answer matching and test-time de-duplication
NUM_MOTION = 4  # moving forward, turning left, turning right, staying
NUM_SPEED = 5  # fast, moderate, slow, very slow, stop
NUM_STEER = 5  # left, slightly left, straight, slightly right, right

__all__ = [
    "CURRENT", "FRAMES_PER_WAYPOINT", "MATCH_DIST", "MAX_OBJ", "NUM_FRAMES", "NUM_MOTION", "NUM_SPEED", "NUM_STEER",
    "NUM_WAYPOINTS", "N_MAX",
]
