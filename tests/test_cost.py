import json

import numpy as np

from smallgot.eval.cost import communication, message_bytes, training_time


def test_training_time_replaces_sleep_epochs_with_median(tmp_path):
    path = tmp_path / "metrics.jsonl"
    times = [30.0, 32.0, 31.0, 9000.0, 33.0, 4000.0, 29.0]
    path.write_text("".join(json.dumps({"epoch": i, "time_s": t}) + "\n" for i, t in enumerate(times)))
    r = training_time(path)
    assert r["epochs"] == 7 and r["outlier_epochs"] == [3, 5]
    assert r["median_epoch_s"] == 32.0
    assert r["raw_s"] == sum(times)
    assert r["cleaned_s"] == 30 + 32 + 31 + 32 + 33 + 32 + 29


def test_message_bytes():
    assert message_bytes(0) == 4 * (12 + 3)
    assert message_bytes(10) == 4 * (10 * 8 + 12 + 3)
    assert message_bytes(10, frames=2) == 4 * (20 * 8 + 12 + 3)


def test_communication_reads_the_other_cavs_boxes(tmp_path):
    for cav, n in (("ego", 5), ("1", 2)):
        (tmp_path / cav).mkdir()
        np.save(tmp_path / cav / "0007_pred.npy", np.zeros((n, 8, 3), np.float32))
    r = communication(tmp_path, [(7, "ego"), (7, "1")])
    assert r["boxes_mean"] == 3.5 and r["boxes_max"] == 5
    assert r["bytes_per_frame_mean"] == (message_bytes(2) + message_bytes(5)) / 2
