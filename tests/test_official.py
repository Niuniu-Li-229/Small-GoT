from smallgot.eval.official import WAYPOINTS, command, find_jobs, parse_metrics

OUTPUT = """args.answers_file:  ../../runs/eval/truth/merge_q9.jsonl
data[0]:  {'id': 0}
gt_boxes.shape:  (3446, 3, 3)
l2_error_avg_1s:  0.25
collision_rate_3s:  0.0123
localization_f1 @ 4.000000: 0.665000
binary classification accuracy:  0.9
f1:  0.5
f1:  0.7
PDMS:  8.8e-01
"""


def test_parse_metrics_keeps_numbers_and_drops_debug_lines():
    m = parse_metrics(OUTPUT)
    assert m["l2_error_avg_1s"] == 0.25
    assert m["collision_rate_3s"] == 0.0123
    assert m["localization_f1 @ 4.000000"] == 0.665
    assert m["binary classification accuracy"] == 0.9
    assert m["f1"] == 0.5 and m["f1 #2"] == 0.7
    assert m["PDMS"] == 0.88
    assert not any(k.startswith(("args", "data", "gt_")) for k in m)


def test_command_uses_official_node_settings():
    cmd = command("runs/eval/s3/seed0/merge_q5.jsonl", "q5")
    assert cmd[cmd.index("--qa-type-id") + 1] == "15"
    assert cmd[cmd.index("--num-future-waypoints") + 1] == "1"
    assert WAYPOINTS["q9"] == 6 and WAYPOINTS["q1"] == 0


def test_find_jobs(tmp_path):
    for rel in ("truth/merge_q9.jsonl", "s3/seed0/merge_q1.jsonl", "s3/seed0/merge_q9.jsonl", "s3/seed0/l2_q9.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("")
    jobs = find_jobs(tmp_path, {"q9"})
    assert [(r, n) for r, n, _ in jobs] == [("s3/seed0", "q9"), ("truth", "q9")]
