import numpy as np
import pytest

from smallgot.data.qa_parser import _objects, _other_cav, _predictions, parse_points
from smallgot.eval.sentences import QA_TYPE_ID, number, q9_sentence, sentence

OBJECT_LABELS = {
    "q1": ["There is a car at (-24.8,-2.3) visible to you. There is a car at (-34.5,6.6) visible to you. ",
           "There is no notable object visible to you."],
    "q2": ["There is a car at (-79.8,20.2) obstructing your view. There is a car at (-42.6,17.4) obstructing "
           "your view. There is a car at (-19.5,0.0) obstructing your view. "],
    "q3": ["There is a car at (-20.5,-0.1) invisible to you. ", "There is no notable object invisible to you."],
    "q4": ["There is a car at (-26.6,-2.5). There is a car at (-35.8,4.1). There is a car at (-63.8,-1.5). ",
           "There is no notable object."],
}
PREDICTION_LABELS = [
    "There is a car at (-20.5,-0.1) moving forward. The predicted future trajectory is [(32.9,1.6)]. "
    "There is a car at (-21.1,1.5) staying at the same location. The predicted future trajectory is [(26.8,3.1)]. ",
    "There is no notable object.",
]
Q6_LABELS = [
    ("1", "CAV_EGO is at (0.0,0.0) moving forward. Its planned future trajectory is [(47.1,1.4)]. "
          "CAV_EGO is a notable object. Its planned future trajectory is its predicted future trajectory. "),
    ("ego", "CAV_1 is at (-75.7,5.2) turning left. Its planned future trajectory is [(-26.8,0.3)]. "
            "CAV_1 is a not notable object. "),
]


def test_number_has_one_decimal_and_no_negative_zero():
    assert number(3.14159) == "3.1"
    assert number(-12.96) == "-13.0"
    assert number(-0.04) == "0.0"
    assert number(np.float32(7.0)) == "7.0"


@pytest.mark.parametrize("node", sorted(OBJECT_LABELS))
def test_object_nodes_rebuild_labels(node):
    for text in OBJECT_LABELS[node]:
        assert sentence(node, _objects(text), "ego") == text


def test_prediction_nodes_rebuild_labels():
    for text in PREDICTION_LABELS:
        for node in ("q5", "q7"):
            assert sentence(node, _predictions(text), "ego") == text


def test_q6_rebuilds_labels_and_names_the_other_cav():
    for asker, text in Q6_LABELS:
        assert sentence("q6", _other_cav(text), asker) == text


def test_q8_sentence():
    assert sentence("q8", {"speed": 3, "steer": 2}, "ego") == (
        "The suggested speed setting is: very slow. The suggested steering setting is: straight.")


def test_invalid_objects_are_left_out():
    answer = {"pos": [[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]], "valid": [True, False, True],
              "motion": [0, -1, 3], "future_3s": [[5.0, 6.0], [0.0, 0.0], [7.0, 8.0]]}
    assert sentence("q4", answer, "ego") == "There is a car at (1.0,2.0). There is a car at (3.0,4.0). "
    assert sentence("q5", answer, "ego").count("There is a car") == 2


def test_q9_sentence_matches_label_format():
    traj = [[-68.0, 3.4], [-59.9, 1.4], [-51.8, 0.5], [-43.9, 0.6], [-35.5, 0.4], [-26.8, 0.3]]
    assert q9_sentence({"traj": traj}) == (
        "The suggested future trajectory is "
        "[(-68.0,3.4),(-59.9,1.4),(-51.8,0.5),(-43.9,0.6),(-35.5,0.4),(-26.8,0.3)].")


def test_q9_sentence_round_trips_through_parser():
    rng = np.random.default_rng(0)
    traj = rng.uniform(-80, 80, (6, 2))
    back = parse_points(q9_sentence({"traj": traj.tolist()}))
    assert back.shape == (6, 2)
    assert np.abs(back - traj).max() <= 0.05 + 1e-4


def test_qa_type_ids():
    assert QA_TYPE_ID["q1"] == 11 and QA_TYPE_ID["q9"] == 19
