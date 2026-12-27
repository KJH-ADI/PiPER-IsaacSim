"""A fully specified supplemental, balanced boundary check. Never a training split."""

import itertools
import numpy as np

ROTATIONS = (-40, -30, -20, -10, 10, 20, 30, 40)
NOISE_SEED = 402126
BASE = ("fixed", "xy", "yaw", "xy_yaw")
ERRORS = {
    "xy5": (5, 0),
    "yaw5": (0, 5),
    "both5": (5, 5),
    "both10": (10, 10),
    "both20": (20, 20),
}
N = 128
SEEDS = (7, 19, 42, 73, 101)


def poses():
    # Use integer grid coordinates to keep vertex inclusion explicit.
    values = [
        (ix * 0.020, iy * 0.0225, np.deg2rad(a))
        for ix, iy in itertools.product(range(-2, 3), repeat=2)
        if max(abs(ix), abs(iy)) == 2
        for a in ROTATIONS
    ]
    return np.array(values, dtype="f4")


def signs():
    combinations = list(itertools.product((-1, 1), repeat=3))
    return np.random.default_rng(NOISE_SEED).permutation(np.array(combinations * 16))


def perturbation(label):
    if label in BASE or label == "geometry":
        return np.zeros((N, 3), dtype="f4")
    xy, angle = ERRORS[label]
    return (signs() * [xy / 40, xy / 45, angle / 40]).astype("f4")


def cells():
    yield "geometry", None, None
    groups = (*BASE, *ERRORS.keys())
    for i, seed in enumerate(SEEDS):
        for label in groups[i:] + groups[:i]:
            mode = "xy_yaw" if label in ERRORS else label
            yield label, seed, f"{seed}-{mode}"


def stem(label, seed):
    return f"edge_{seed or 0}_{label}"


def agent_type():
    # Import only inside the Kit worker or a CPU test. The intervention is limited
    # to the first actor's observation. Environment reset and reward see the truth.
    from training.waypoint_ppo import PlaceAgent

    class Perturbed(PlaceAgent):
        offset = None

        def dist(self, j, x):
            if j == 0:
                x = x.clone()
                x[:, :3] += self.offset
            return super().dist(j, x)

    return Perturbed
