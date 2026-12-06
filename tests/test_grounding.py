import json

import numpy as np
import pytest

from smallgot.training.grounding import _objects, evaluate_file, notable_f1, q4_f1

A = np.array


def test_objects_keeps_valid_and_rounds_like_the_sentences():
    out = _objects([[1.04, 2.06], [9.0, 9.0], [0.0, 0.0]], [True, True, False])
    np.testing.assert_allclose(out, [[1.0, 2.1], [9.0, 9.0]])


def test_q4_scores_only_samples_with_objects_on_both_sides():
    gts = [A([[0.0, 0.0]]), A([[5.0, 5.0]]), np.zeros((0, 2))]
    preds = [A([[1.0, 0.0]]), np.zeros((0, 2)), A([[3.0, 3.0]])]  # samples 2 and 3 are skipped
    assert q4_f1(gts, preds) == {"f1": 1.0, "precision": 1.0, "recall": 1.0}


def test_q4_uses_any_match_and_inclusive_threshold():
    # two answers next to one label object: both answers count as correct (no one-to-one).
    gts = [A([[0.0, 0.0], [50.0, 0.0]])]
    preds = [A([[4.0, 0.0], [-1.0, 0.0]])]  # 4.0 m exactly is still correct (<=)
    r = q4_f1(gts, preds)
    assert r["precision"] == 1.0 and r["recall"] == 0.5


def test_notable_matches_one_to_one_and_counts_every_sample():
    gts = [A([[0.0, 0.0], [50.0, 0.0]]), A([[9.0, 9.0]])]
    preds = [A([[1.0, 0.0], [-1.0, 0.0]]), np.zeros((0, 2))]
    r = notable_f1(gts, preds)
    # one pair matched within 4 m; the second answer is matched to the far label object.
    assert r["precision"] == pytest.approx(1 / 2) and r["recall"] == pytest.approx(1 / 3)


def test_notable_threshold_is_strict():
    assert notable_f1([A([[0.0, 0.0]])], [A([[4.0, 0.0]])])["f1"] == 0.0
    assert notable_f1([A([[0.0, 0.0]])], [A([[3.9, 0.0]])])["f1"] == 1.0


def test_evaluate_file_skips_missing_nodes_and_checks_coverage(tmp_path):
    labels = {(0, 1, "ego"): {"q4": A([[0.0, 0.0]])}}
    rec = {"scenario": 0, "t": 1, "asker": "ego", "answers": {"q4": {"pos": [[0.5, 0.0]] * 3, "valid": [True, False, False]}}}
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps(rec) + "\n")
    res = evaluate_file(path, labels, nodes=("q4", "q1"), thresholds=(4.0,))
    assert set(res) == {"q4"} and res["q4"][4.0]["f1"] == 1.0
    with pytest.raises(ValueError):
        evaluate_file(path, {**labels, (0, 2, "ego"): {"q4": A([[0.0, 0.0]])}}, nodes=("q4",))
