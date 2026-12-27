"""No network or code generation. Providers return a bounded numeric patch only."""

from typing import Protocol
from copy import deepcopy
import math


class Proposer(Protocol):
    def propose(self, feedback: dict, axis: str, number: int) -> dict: ...


def validate(patch, axis):
    allowed = {"reward": {"reach", "grasp", "lift"}, "lr": {"lr"}}[axis]
    if type(patch) != dict or not patch or not set(patch) <= allowed:
        raise ValueError("허용된 보상 또는 학습률만 변경할 수 있습니다.")
    for k, v in patch.items():
        lo, hi = (0.0001, 0.01) if k == "lr" else (0.0, 8.0)
        if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError("후보 범위를 벗어났습니다.")
    return patch


class LocalRules:
    def propose(self, feedback, axis, number):
        failures = feedback["failures"]
        if axis == "lr":
            return {
                "lr": max(
                    0.0001,
                    min(0.01, feedback["params"]["lr"] * [0.5, 1.5, 0.8][number - 2]),
                )
            }
        keys = ["grasp", "lift", "reach"]
        if failures["low_or_unstable"] > failures["no_hold"]:
            keys[0], keys[1] = keys[1], keys[0]
        k = keys[number - 2]
        value = feedback["params"][k]
        return {k: min(8.0, 1.45 * value + 0.25) if value < 8 else 6.0}


def proposal_input(config, feedback, history):
    """Small read-only snapshot for a future provider. Do not pass executable code."""
    return deepcopy(
        {
            **feedback,
            "goal": config["goal"],
            "task": "PiPER single 40mm cube lift and hold, 1.6s, PhysX",
            "observations": [
                "6 joint positions",
                "gap",
                "cube y",
                "cube height",
                "alignment",
                "phase",
            ],
            "controls": ["alignment", "closure", "rise"],
            "span_mm": config.get("span_mm", 12),
            "axis": config["search"],
            "allowed": {"lr": [0.0001, 0.01]}
            if config["search"] == "lr"
            else {k: [0.0, 8.0] for k in ("reach", "grasp", "lift")},
            "curve": [
                row for row in history if row["round"] == feedback.get("best_round")
            ],
        }
    )


def candidate(config, feedback, number, provider=None):
    if number == 1:
        return config.copy()
    base = {k: feedback["params"][k] for k in ("reach", "grasp", "lift", "lr")}
    patch = (provider or LocalRules()).propose(
        deepcopy(feedback), config["search"], number
    )
    result = config | base | validate(patch, config["search"])
    if not any(result[k] for k in ("reach", "grasp", "lift")):
        raise ValueError("zero reward")
    return result
