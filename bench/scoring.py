"""Deterministic scoring of model output against a task's ground truth."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

NUM_TOLERANCE = 0.15  # one rounding step of a 1-decimal Celsius value, plus float slack

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


@dataclass(frozen=True)
class Score:
    json_valid: bool       # output parsed as a JSON object
    schema_valid: bool     # required keys with the right types
    device_ok: bool
    readings_ok: bool      # same sensor set, every value within tolerance
    max_ok: bool
    alert_ok: bool

    @property
    def correct(self) -> bool:
        return self.schema_valid and self.device_ok and self.readings_ok and self.max_ok and self.alert_ok


def extract_json(text: str) -> dict | None:
    """Pull one JSON object out of raw model text (tolerates think blocks and code fences)."""
    text = _THINK.sub("", text or "").strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _is_num(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _close(a: object, b: float) -> bool:
    return _is_num(a) and abs(float(a) - b) <= NUM_TOLERANCE


def schema_ok(obj: dict) -> bool:
    readings = obj.get("readings_c")
    return (
        isinstance(obj.get("device_id"), str)
        and isinstance(readings, dict)
        and all(isinstance(k, str) and _is_num(v) for k, v in readings.items())
        and _is_num(obj.get("max_c"))
        and isinstance(obj.get("alert"), bool)
    )


def score(text: str, expected: dict) -> Score:
    obj = extract_json(text)
    if obj is None:
        return Score(False, False, False, False, False, False)
    if not schema_ok(obj):
        return Score(True, False, False, False, False, False)
    got = obj["readings_c"]
    want = expected["readings_c"]
    readings_ok = set(got) == set(want) and all(_close(got[k], want[k]) for k in want)
    return Score(
        json_valid=True,
        schema_valid=True,
        device_ok=obj["device_id"].strip() == expected["device_id"],
        readings_ok=readings_ok,
        max_ok=_close(obj["max_c"], expected["max_c"]),
        alert_ok=obj["alert"] is expected["alert"],
    )
