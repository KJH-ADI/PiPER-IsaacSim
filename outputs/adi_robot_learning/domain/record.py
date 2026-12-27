"""Evidence for both arms, including commands withheld by the interlock."""

import numpy as np
import torch
from records import append
from .criteria import EVENTS, CODES, ABORT
from .cases import VERSION
from evaluation.placement import HZ


def summarize(env, idx=slice(None)):
    s = {k: v[idx] for k, v in env.stats.items()}
    n = len(s["code"])
    counts = {k: int(s[k].sum()) for k in EVENTS}
    failures = dict(
        zip(CODES[1:], torch.bincount(s["code"], minlength=len(CODES))[1:].tolist())
    )
    aborts = dict(
        zip(ABORT[1:], torch.bincount(s["abort"], minlength=len(ABORT))[1:].tolist())
    )
    return dict(
        episodes=n,
        successes=counts["success"],
        counts=counts,
        failures=failures,
        aborts=aborts,
        success_rate=counts["success"] / n,
        mean_landing_error_mm=float(s["landing_error_mm"].mean()),
        mean_lift_mm=float(s["lift_height_mm"].mean()),
    )


def capture(env, folder, stem, idx=slice(None), **metadata):
    s = {k: v[idx].cpu().numpy() for k, v in env.stats.items()}

    def copy(t):
        return t[:, idx].cpu().numpy()

    np.savez_compressed(
        folder / (stem + ".npz"),
        version=VERSION,
        hz=HZ,
        states=copy(env.trace),
        force_n=copy(env.loads),
        velocity=copy(env.velocity),
        command=copy(env.command),
        command_velocity=copy(env.cmd_velocity),
        cases=env.trials[idx],
        readback=env.observed[idx],
        sensed=env.sensed[idx].cpu().numpy(),
        inputs=copy(env.inputs),
        actions=env.actions[idx].cpu().numpy(),
        **s,
    )
    info = dict(stem=stem, **metadata, **summarize(env, idx))
    append(folder / "comparison.jsonl", info)
    print(stem, info["counts"], info["aborts"], flush=True)
    return info
