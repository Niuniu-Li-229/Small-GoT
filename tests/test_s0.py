import numpy as np
import pytest

from smallgot.eval.s0 import constant_velocity, predict


def pose(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    m[:2, 3] = [x, y]
    return m.reshape(-1).tolist()


class FakeData:
    split = "test"

    def __init__(self, ego_xy, cav_xy, scenarios, ego_yaw=0.0):
        self.scenario_of = dict(enumerate(scenarios))
        self.entries = {}
        for t, ((ex, ey), (cx, cy)) in enumerate(zip(ego_xy, cav_xy)):
            e = {"cav_ego_lidar_pose": pose(ex, ey, ego_yaw), "cav_1_lidar_pose": pose(cx, cy, 0.0)}
            for asker in ("ego", "1"):
                self.entries[(t, asker)] = {19: e}
        self.keys = sorted(self.entries)

    def __len__(self):
        return len(self.keys)


def test_constant_velocity_extrapolates_every_half_second():
    traj = constant_velocity(np.array([0.0, 0.0]), np.array([1.0, 0.5]))
    assert traj.shape == (6, 2)
    assert np.allclose(traj[0], [6.0, 3.0])
    assert np.allclose(traj[-1], [31.0, 15.5])


def test_ego_moving_forward_in_its_own_frame():
    data = FakeData([(100.0, 50.0), (101.0, 50.0)], [(0.0, 0.0), (0.0, 0.0)], [0, 0])
    rows = {(r["t"], r["asker"]): r for r in predict(data)}
    traj = np.array(rows[(1, "ego")]["answers"]["q9"]["traj"])
    assert np.allclose(traj[:, 0], [5, 10, 15, 20, 25, 30]) and np.allclose(traj[:, 1], 0)


def test_other_cav_is_expressed_in_ego_frame():
    data = FakeData([(0.0, 0.0), (0.0, 0.0)], [(10.0, 0.0), (10.0, 2.0)], [0, 0], ego_yaw=np.pi / 2)
    rows = {(r["t"], r["asker"]): r for r in predict(data)}
    traj = np.array(rows[(1, "1")]["answers"]["q9"]["traj"])
    assert np.allclose(traj[0], [2.0 + 10.0, -10.0])
    assert np.allclose(traj[-1], [2.0 + 60.0, -10.0])


def test_first_frame_of_a_scenario_stays_still():
    data = FakeData([(0.0, 0.0), (5.0, 0.0), (6.0, 0.0)], [(0.0, 0.0)] * 3, [0, 1, 1])
    rows = {(r["t"], r["asker"]): r for r in predict(data)}
    first = np.array(rows[(1, "ego")]["answers"]["q9"]["traj"])
    assert np.allclose(first, 0)
    assert rows[(1, "ego")]["scenario"] == 1


def test_one_prediction_per_sample():
    data = FakeData([(0.0, 0.0), (1.0, 0.0)], [(0.0, 0.0)] * 2, [0, 0])
    rows = predict(data)
    assert len(rows) == len(data)
    assert {(r["t"], r["asker"]) for r in rows} == set(data.keys)
