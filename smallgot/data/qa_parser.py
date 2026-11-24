"""Parse the 9 V2V-GoT-QA answers of one sample into numeric labels.

One sample = (frame t, asker). Input: dict {qa_type_id (11..19): json entry}.
All positions are in the ego(t) frame (docs/data_interface.md section 3).
Formats and encodings are verified by tools/check_labels.py.
"""
import re

import numpy as np

MAX_OBJ = 3  # answers list at most 3 objects ("sm3")
MOTION = ["moving forward", "turning left", "turning right", "staying at the same location"]
SPEED = ["fast", "moderate", "slow", "very slow", "stop"]
STEER = ["left", "slightly left", "straight", "slightly right", "right"]

_NUM = r"(-?\d+(?:\.\d+)?)"
_PT = re.compile(r"\(\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\)")
_OBJ = re.compile(r"There is a car at \(" + _NUM + "," + _NUM + r"\)")
_PRED = re.compile(r"There is a car at \(" + _NUM + "," + _NUM + r"\) (" + "|".join(MOTION) +
                   r")\. The predicted future trajectory is \[\(" + _NUM + "," + _NUM + r"\)\]")
_CAV = re.compile(r"CAV_\w+ is at \(" + _NUM + "," + _NUM + r"\) (" + "|".join(MOTION) +
                  r")\. Its planned future trajectory is \[\(" + _NUM + "," + _NUM + r"\)\]")
_ASKER = re.compile(r"I am CAV_\w+ at \(" + _NUM + "," + _NUM + r"\)")


class ParseError(ValueError):
    pass


def parse_points(text):
    """'[(x,y),(x,y),...]' -> (K, 2) float32."""
    return np.array([[float(x), float(y)] for x, y in _PT.findall(text)], dtype=np.float32).reshape(-1, 2)


def _answer(entry):
    return entry["conversations"][1]["value"]


def _question(entry):
    return entry["conversations"][0]["value"]


def _objects(text):
    """Q1-Q4: list of object positions -> pos (3, 2), valid (3,)."""
    found = [(float(x), float(y)) for x, y in _OBJ.findall(text)]
    if len(found) > MAX_OBJ:
        raise ParseError(f"more than {MAX_OBJ} objects: {text!r}")
    if not found and "no notable object" not in text:
        raise ParseError(f"no object and no 'no notable object': {text!r}")
    pos = np.zeros((MAX_OBJ, 2), np.float32)
    valid = np.zeros(MAX_OBJ, bool)
    for i, p in enumerate(found):
        pos[i], valid[i] = p, True
    return {"pos": pos, "valid": valid}


def _predictions(text):
    """Q5 / Q7: objects with motion class and 3.0 s position."""
    found = _PRED.findall(text)
    if len(found) != len(_OBJ.findall(text)):
        raise ParseError(f"could not parse every predicted object: {text!r}")
    out = _objects(text)
    out["motion"] = np.full(MAX_OBJ, -1, np.int64)
    out["future_3s"] = np.zeros((MAX_OBJ, 2), np.float32)
    for i, (_, _, word, fx, fy) in enumerate(found):
        out["motion"][i] = MOTION.index(word)
        out["future_3s"][i] = (float(fx), float(fy))
    return out


def _other_cav(text):
    """Q6. 'notable' is decided only by 'is a notable' / 'not notable', exactly like the official
    eval; this also sidesteps the '%s is a not notable object.' bug in the test split."""
    m = _CAV.search(text)
    if m is None:
        raise ParseError(f"cannot parse Q6: {text!r}")
    is_notable, not_notable = "is a notable" in text, "not notable" in text
    if is_notable == not_notable:
        raise ParseError(f"Q6 notable flag ambiguous: {text!r}")
    x, y, word, fx, fy = m.groups()
    return {"notable": np.int64(is_notable), "motion": np.int64(MOTION.index(word)),
            "pos": np.array([x, y], np.float32), "future_3s": np.array([fx, fy], np.float32)}


def parse_sample(entries):
    """entries: {qa_type_id: json entry} for qa_type_id 11..19 of one (frame, asker).

    Returns (labels, own_plan, asker_pos):
      labels    : {'q1'..'q9': dict of numpy arrays} -- see docs/data_interface.md section 6.1
      own_plan  : (6, 2) asker's own planned trajectory == Q9 label. HEAD-ONLY input, never encoder.
      asker_pos : (2,) asker position stated in the question
    """
    missing = set(range(11, 20)) - set(entries)
    if missing:
        raise ParseError(f"missing qa_type_id {sorted(missing)}")
    labels = {f"q{q}": _objects(_answer(entries[10 + q])) for q in (1, 2, 3, 4)}
    labels["q5"] = _predictions(_answer(entries[15]))
    labels["q6"] = _other_cav(_answer(entries[16]))
    labels["q7"] = _predictions(_answer(entries[17]))
    e8 = entries[18]
    labels["q8"] = {"speed": np.int64(e8["suggested_speed_idx"]), "steer": np.int64(e8["suggested_steering_idx"])}
    traj = parse_points(_answer(entries[19]))
    if traj.shape != (6, 2):
        raise ParseError(f"Q9 trajectory shape {traj.shape}")
    labels["q9"] = {"traj": traj}

    own_plan = parse_points(entries[11]["future_trajectory_str_in_ego"])
    m = _ASKER.search(_question(entries[11]))
    if m is None or own_plan.shape != (6, 2):
        raise ParseError("cannot parse asker position / own plan")
    asker_pos = np.array(m.groups(), np.float32)
    return labels, own_plan, asker_pos
