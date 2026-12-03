import json

import numpy as np
import pytest

from smallgot.eval.merge import build_rows, build_truth_rows, q9_l2, write_jsonl
from smallgot.eval.sentences import q9_sentence

TRAJ = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0], [5.0, 0.0], [6.0, 0.0]]


class FakeData:
    split = "test"

    def __init__(self):
        self.keys = [(0, "1"), (0, "ego"), (1, "1"), (1, "ego")]
        self.scenario_of = {0: 0, 1: 0}
        self.entries = {
            key: {19: {"global_timestamp_index": key[0], "asker_cav_id": key[1],
                       "conversations": [{"from": "human", "value": "q"},
                                         {"from": "gpt", "value": q9_sentence({"traj": TRAJ})}]}}
            for key in self.keys}

    def __len__(self):
        return len(self.keys)

    def raw_entries(self, i):
        return self.entries[self.keys[i]]


def predictions(shift=(0.0, 0.0)):
    traj = (np.array(TRAJ) + shift).tolist()
    return [{"scenario": 0, "t": t, "asker": a, "answers": {"q9": {"traj": traj}}}
            for t, a in reversed(FakeData().keys)]


def test_rows_keep_raw_fields_and_add_outputs():
    data = FakeData()
    rows = build_rows(data, predictions((3.0, 4.0)), "q9")
    assert [(r["global_timestamp_index"], r["asker_cav_id"]) for r in rows] == list(reversed(data.keys))
    assert rows[0]["outputs"].startswith("The suggested future trajectory is [(4.0,4.0),")
    assert "outputs" not in data.raw_entries(0)[19]


def test_truth_rows_have_zero_l2():
    l2 = q9_l2(build_truth_rows(FakeData(), "q9"))
    assert l2["official"]["avg"] == 0 and l2["point"]["avg"] == 0


def test_l2_constant_shift():
    l2 = q9_l2(build_rows(FakeData(), predictions((3.0, 4.0)), "q9"))
    for kind in ("official", "point"):
        for k in ("1s", "2s", "3s", "avg"):
            assert l2[kind][k] == pytest.approx(5.0)


def test_official_l2_averages_waypoints_up_to_the_horizon():
    data = FakeData()
    rows = build_truth_rows(data, "q9")
    traj = np.array(TRAJ)
    traj[:, 1] += np.arange(6)
    for r in rows:
        r["outputs"] = q9_sentence({"traj": traj})
    l2 = q9_l2(rows)
    assert l2["official"]["1s"] == pytest.approx(0.5)
    assert l2["official"]["2s"] == pytest.approx(1.5)
    assert l2["official"]["3s"] == pytest.approx(2.5)
    assert l2["point"]["1s"] == pytest.approx(1.0)
    assert l2["point"]["2s"] == pytest.approx(3.0)
    assert l2["point"]["3s"] == pytest.approx(5.0)


def test_missing_prediction_raises():
    with pytest.raises(ValueError):
        build_rows(FakeData(), predictions()[:-1], "q9")


def test_duplicate_prediction_raises():
    preds = predictions()
    preds[-1] = preds[0]
    with pytest.raises(ValueError):
        build_rows(FakeData(), preds, "q9")


def test_unknown_sample_raises():
    preds = predictions()
    preds[0]["t"] = 99
    with pytest.raises(KeyError):
        build_rows(FakeData(), preds, "q9")


def test_missing_node_raises():
    with pytest.raises(KeyError):
        build_rows(FakeData(), predictions(), "q8")


def test_write_jsonl_one_row_per_line(tmp_path):
    rows = build_truth_rows(FakeData(), "q9")
    path = tmp_path / "a" / "merge_q9.jsonl"
    write_jsonl(rows, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and json.loads(lines[0]) == rows[0]
