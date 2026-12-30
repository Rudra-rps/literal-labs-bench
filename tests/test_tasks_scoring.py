import json
import re

from bench.scoring import extract_json, score
from bench.tasks import c_to_f, f_to_c, generate_tasks


def perfect_answer(expected: dict) -> str:
    return json.dumps(expected)


def test_task_set_is_deterministic():
    a = generate_tasks(5, seed=3)
    b = generate_tasks(5, seed=3)
    assert [(t.task_id, t.prompt, t.expected) for t in a] == [(t.task_id, t.prompt, t.expected) for t in b]
    assert [t.prompt for t in generate_tasks(5, seed=4)] != [t.prompt for t in a]


def test_task_levels_and_ground_truth_are_consistent():
    tasks = generate_tasks(20, seed=7)
    assert [t.level for t in tasks].count(1) == 20
    for t in tasks:
        e = t.expected
        assert e["max_c"] == max(e["readings_c"].values())
        assert e["device_id"] in t.prompt
        limit = float(t.prompt.split("Alert limit is ")[1].split(" C")[0])
        assert e["alert"] == (e["max_c"] > limit)
        if t.level == 1:
            assert " F" not in t.prompt
        if t.level == 3:
            assert "historical" in t.prompt


def test_fahrenheit_values_in_prompt_convert_to_ground_truth():
    for t in generate_tasks(20, seed=11):
        shown = re.findall(r"(\w+) reads (-?\d+(?:\.\d+)?) ([CF])", t.prompt)
        assert {name for name, _, _ in shown} == set(t.expected["readings_c"])
        for name, value, unit in shown:
            got = f_to_c(float(value)) if unit == "F" else float(value)
            assert abs(got - t.expected["readings_c"][name]) < 1e-9, (t.task_id, name, value, unit)


def test_conversion_helpers():
    assert f_to_c(212) == 100.0
    assert c_to_f(37.0) == 98.6


def test_perfect_answer_scores_correct():
    for t in generate_tasks(3):
        assert score(perfect_answer(t.expected), t.expected).correct


def test_wrapped_output_is_still_parsed():
    t = generate_tasks(1)[0]
    text = "<think>hmm</think>\nHere you go:\n```json\n" + perfect_answer(t.expected) + "\n```"
    assert score(text, t.expected).correct


def test_invalid_json_and_wrong_schema():
    t = generate_tasks(1)[0]
    s = score("not json at all", t.expected)
    assert not s.json_valid and not s.correct
    s = score('{"device_id": 5, "readings_c": [], "max_c": "hot", "alert": "yes"}', t.expected)
    assert s.json_valid and not s.schema_valid and not s.correct
    assert extract_json("[1, 2]") is None


def test_field_level_errors_are_isolated():
    t = generate_tasks(4)[-1]
    wrong = dict(t.expected, alert=not t.expected["alert"])
    s = score(json.dumps(wrong), t.expected)
    assert s.readings_ok and s.max_ok and not s.alert_ok and not s.correct

    readings = dict(t.expected["readings_c"])
    k = next(iter(readings))
    readings[k] = readings[k] + 1.0
    s = score(json.dumps(dict(t.expected, readings_c=readings)), t.expected)
    assert not s.readings_ok and not s.correct

    extra = dict(t.expected["readings_c"], temp_ghost=10.0)
    assert not score(json.dumps(dict(t.expected, readings_c=extra)), t.expected).readings_ok


def test_tolerance_accepts_rounding_but_not_bool_numbers():
    t = generate_tasks(1)[0]
    near = {k: v + 0.1 for k, v in t.expected["readings_c"].items()}
    assert score(json.dumps(dict(t.expected, readings_c=near)), t.expected).readings_ok
    assert not score(json.dumps(dict(t.expected, max_c=True)), t.expected).schema_valid
