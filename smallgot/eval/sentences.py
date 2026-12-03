from smallgot.data.qa_parser import MOTION, SPEED, STEER

QA_TYPE_ID = {f"q{k}": 10 + k for k in range(1, 10)}
OTHER_CAV = {"ego": "CAV_1", "1": "CAV_EGO"}


def number(v):
    s = f"{float(v):.1f}"
    return "0.0" if s == "-0.0" else s


def point(p):
    return f"({number(p[0])},{number(p[1])})"


def points(ps):
    return "[" + ",".join(point(p) for p in ps) + "]"


def valid_indices(answer):
    return [i for i, v in enumerate(answer["valid"]) if v]


def objects(answer, suffix, none):
    found = valid_indices(answer)
    if not found:
        return none
    return "".join(f"There is a car at {point(answer['pos'][i])}{suffix}. " for i in found)


def predictions(answer):
    found = valid_indices(answer)
    if not found:
        return "There is no notable object."
    return "".join(f"There is a car at {point(answer['pos'][i])} {MOTION[int(answer['motion'][i])]}. "
                   f"The predicted future trajectory is [{point(answer['future_3s'][i])}]. " for i in found)


def q1_sentence(answer, asker):
    return objects(answer, " visible to you", "There is no notable object visible to you.")


def q2_sentence(answer, asker):
    return objects(answer, " obstructing your view", "There is no notable object obstructing your view.")


def q3_sentence(answer, asker):
    return objects(answer, " invisible to you", "There is no notable object invisible to you.")


def q4_sentence(answer, asker):
    return objects(answer, "", "There is no notable object.")


def q5_sentence(answer, asker):
    return predictions(answer)


def q6_sentence(answer, asker):
    name = OTHER_CAV[asker]
    head = (f"{name} is at {point(answer['pos'])} {MOTION[int(answer['motion'])]}. "
            f"Its planned future trajectory is [{point(answer['future_3s'])}]. ")
    if int(answer["notable"]):
        return head + f"{name} is a notable object. Its planned future trajectory is its predicted future trajectory. "
    return head + f"{name} is a not notable object. "


def q7_sentence(answer, asker):
    return predictions(answer)


def q8_sentence(answer, asker):
    return (f"The suggested speed setting is: {SPEED[int(answer['speed'])]}. "
            f"The suggested steering setting is: {STEER[int(answer['steer'])]}.")


def q9_sentence(answer, asker="ego"):
    return f"The suggested future trajectory is {points(answer['traj'])}."


SENTENCES = {f"q{k}": globals()[f"q{k}_sentence"] for k in range(1, 10)}


def sentence(node, answer, asker):
    return SENTENCES[node](answer, asker)
