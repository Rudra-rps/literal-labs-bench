"""Seeded synthetic task set: turn an IIoT maintenance note into a fixed JSON record.

Every task carries its own ground truth, so scoring needs no model and no human labels.
Three difficulty levels isolate the skills that tend to break first at lower precision:
  1 = copy values (all temperatures already in Celsius)
  2 = copy + unit conversion (some temperatures in Fahrenheit)
  3 = conversion + distractors (historical / other-device values that must be ignored)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

SENSORS = ("temp_inlet", "temp_outlet", "temp_motor", "temp_ambient")
DEVICE_PREFIXES = ("PLC", "RTU", "GW", "PUMP", "CNC")

SYSTEM_PROMPT = (
    "You extract sensor readings from maintenance notes. Reply with one JSON object and nothing else.\n"
    "Schema:\n"
    '{"device_id": string, "readings_c": {<sensor_name>: number}, "max_c": number, "alert": boolean}\n'
    "Rules:\n"
    "- readings_c holds every CURRENT temperature reading for the named device, in degrees Celsius.\n"
    "- Convert Fahrenheit with C = (F - 32) * 5 / 9 and round to 1 decimal place.\n"
    "- Ignore historical readings and readings from other devices.\n"
    "- max_c is the largest value in readings_c.\n"
    "- alert is true if max_c is strictly greater than the stated limit, otherwise false."
)


@dataclass(frozen=True)
class Task:
    task_id: str
    level: int
    prompt: str
    expected: dict = field(hash=False)


def f_to_c(f: float) -> float:
    return round((f - 32) * 5 / 9, 1)


def c_to_f(c: float) -> float:
    return round(c * 9 / 5 + 32, 1)


def _make_task(rng: random.Random, index: int, level: int) -> Task:
    device = f"{rng.choice(DEVICE_PREFIXES)}-{rng.randint(1000, 9999)}"
    n_sensors = rng.randint(2, 3) if level == 1 else rng.randint(3, 4)
    sensors = rng.sample(SENSORS, n_sensors)
    limit_c = rng.choice((60, 70, 75, 80, 85, 90))

    readings_c: dict[str, float] = {}
    phrases: list[str] = []
    for name in sensors:
        # Bias some readings near the limit so the alert decision is not trivial.
        if rng.random() < 0.4:
            c = round(limit_c + rng.uniform(-6, 6), 1)
        else:
            c = round(rng.uniform(18, limit_c - 8), 1)
        use_f = level >= 2 and rng.random() < 0.6
        if use_f:
            f = c_to_f(c)
            c = f_to_c(f)  # ground truth is what a correct conversion of the shown value gives
            phrases.append(f"{name} reads {f} F")
        else:
            phrases.append(f"{name} reads {c} C")
        readings_c[name] = c

    rng.shuffle(phrases)
    body = "; ".join(phrases)
    note = f"Inspection of {device}: {body}. Alert limit is {limit_c} C."

    if level == 3:
        other = f"{rng.choice(DEVICE_PREFIXES)}-{rng.randint(1000, 9999)}"
        hist_sensor = rng.choice(sensors)
        distractors = [
            f"Last week {hist_sensor} on {device} peaked at {round(limit_c + rng.uniform(8, 20), 1)} C (historical, resolved).",
            f"Neighbouring unit {other} shows temp_inlet {round(limit_c + rng.uniform(5, 15), 1)} C.",
        ]
        rng.shuffle(distractors)
        note = f"{distractors[0]} {note} {distractors[1]}"

    max_c = max(readings_c.values())
    expected = {
        "device_id": device,
        "readings_c": readings_c,
        "max_c": max_c,
        "alert": max_c > limit_c,
    }
    return Task(task_id=f"L{level}-{index:03d}", level=level, prompt=note, expected=expected)


def generate_tasks(n_per_level: int = 10, seed: int = 7) -> list[Task]:
    """Same seed -> byte-identical task list on any machine."""
    rng = random.Random(seed)
    tasks: list[Task] = []
    for level in (1, 2, 3):
        for i in range(n_per_level):
            tasks.append(_make_task(rng, i, level))
    return tasks
