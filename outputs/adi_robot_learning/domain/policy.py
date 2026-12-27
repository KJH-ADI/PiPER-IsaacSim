"""Nine actions in six phases. State feedback, no actions copied from the baseline."""

import math
import numpy as np
import torch
from torch import nn
from training.waypoint_ppo import DECISIONS, SIZES, feed
from evaluation.placement import PHASES
from .criteria import CLOSE, UP, LOW, OVER, OPEN
from .cases import TARGET

SCHEMA = "variable-cube-2"
# Existing 14 kinematic inputs plus nominal side, inner dimensions and rim height.
INPUTS = (
    (0, 1, 2),
    (14, 4),
    (4, 5, 17, 14),
    (3, 4),
    (3, 4, 6, 14, 15, 16, 17),
    (14, 16, 17),
)
STEPS = tuple(DECISIONS)


def observed(obs, shape):
    extra = (shape - shape.new_tensor([0.04, 0.145, 0.120, 0.080])) / shape.new_tensor(
        [0.01, 0.04, 0.028, 0.014]
    )
    return torch.cat((obs, extra), 1)


def geometry(j, x, shape):
    """Size-aware analytic comparator using the same IK and constraints."""
    a = x.new_zeros(len(x), SIZES[j])
    side, w, d, h = shape.unbind(1)
    if j == 0:
        a[:] = x[:, :3] * x.new_tensor([0.040 / 0.055, 0.045 / 0.060, 40 / 48])
    elif j == 1:
        a[:, 0] = (0.034 - (side - 0.015)) / 0.024
    elif j == 2:
        z = (side - 0.004 + 0.25 * (h - 0.082).clamp(0, 0.016)).clamp(0.022, 0.047)
        a[:, 0] = ((z + h + 0.020).clamp(0.115, 0.155) - 0.101) / 0.055
    elif j == 3:
        a[:, 1] = (TARGET[1] - 0.015) / 0.175
    elif j == 4:
        a[:, 0] = (0.024 - (0.016 + (h - 0.08).clamp(0, 0.012) * 0.20)) / 0.012
    elif j == 5:
        clearance = (d - 0.094).clamp(0.0055, 0.009)
        a[:, 0] = (side + clearance - 0.045) / 0.023
    return a.clamp(-1, 1)


@torch.no_grad()
def rollout(
    env,
    data,
    method,
    actor=None,
    *,
    train=False,
    protected=True,
    fault="none",
    observation=None,
):
    if (
        method not in ("geometry", "ppo", "legacy", "initial")
        or train
        and method != "ppo"
    ):
        raise ValueError("bad policy")
    x = env.rollout_reset(
        data,
        protected=protected,
        fault=fault,
        legacy=method == "legacy",
        observation=observation,
    )
    batch, actions, inputs = [], [], []
    for i in range(len(PHASES)):
        a = x.new_zeros((env.num_envs, 3))
        if i in STEPS:
            j = len(inputs)
            x = observed(x, env.sensed)
            inputs.append(x)
            if method == "geometry":
                chosen = geometry(j, x, env.sensed)
            else:
                d = actor.dist(j, x)
                latent = d.sample() if train else d.mean
                chosen = latent.tanh()
                if train:
                    batch.append(
                        (
                            x,
                            latent,
                            d.log_prob(latent).sum(1),
                            actor.value[j](x[:, :7]).flatten(),
                        )
                    )
            a[:, : SIZES[j]] = chosen
            actions.append(chosen)
        obs, _, term, trunc, _ = env.step(a)
        x = obs["policy"]
    if (
        not term.all()
        or trunc.any()
        or not all(
            torch.isfinite(v).all()
            for v in (env.trace, env.velocity, env.loads, env.command, env.cmd_velocity)
        )
    ):
        raise RuntimeError("invalid trajectory")
    env.inputs = torch.stack(inputs)
    env.actions = torch.cat(actions, 1)
    env.readback()
    return batch


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.noise = 1.0
        self.actor = nn.ModuleList(feed(len(cols), w) for cols, w in zip(INPUTS, SIZES))
        self.value = nn.ModuleList(feed(7, 1) for _ in SIZES)
        self.logstd = nn.ParameterList(
            nn.Parameter(torch.full((dim,), -0.83)) for dim in SIZES
        )

    def dist(self, j, x):
        mean = self.actor[j](x[:, INPUTS[j]])
        return torch.distributions.Normal(
            mean, self.logstd[j].clamp(-3.0, -0.25).exp() * self.noise
        )

    def update(self, opt, batch, rewards, mask):
        # Actions after a blocked decision have no physical effect. Remove
        # them from the objective and terminate the corresponding returns.
        m = mask.bool()
        n = rewards.shape[1]
        acc = torch.zeros_like(rewards[0])
        mini = []
        for j in reversed(range(len(batch))):
            x, a, logp, v = [z[:n] for z in batch[j]]
            acc = (rewards[j] + 0.50 * acc) * m[j]
            valid = m[j]
            if valid.sum() < 4:
                continue
            adv = (acc - v)[valid]
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
            mini.append((j, x[valid], a[valid], logp[valid], adv, acc[valid]))
        for epoch in range(6):
            terms, kl = [], []
            for j, x, a, lp, adv, returns in mini:
                d = self.dist(j, x)
                lr = d.log_prob(a).sum(1) - lp
                ratio = lr.exp()
                pi = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                val = (self.value[j](x[:, :7]).flatten() - returns).square().mean()
                kl.append(((ratio - 1) - lr).detach().mean())
                terms.append(pi + 0.1 * val - 0.001 * d.entropy().mean())
            mean_kl = torch.stack(kl).mean()
            if mean_kl > 0.030:
                break
            opt.zero_grad(set_to_none=True)
            torch.stack(terms).sum().backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        return float(mean_kl)


def feedback(env):
    t, s = env.trace, env.stats
    n = env.num_envs
    q = t[[48, UP, OVER, LOW], :, :6]
    xyz, r, _ = env.solver.fk(q.reshape(-1, 6).cpu().numpy().astype(np.float64))
    tip = t.new_tensor(xyz).reshape(4, n, 3)
    yaw = t.new_tensor(np.arctan2(-r[:n, 0, 0], r[:n, 1, 0]))
    # Measure the real approach relative to the closest square orientation.
    target = (env.spawns[:, 2] + math.pi / 4) % (math.pi / 2) - math.pi / 4
    dif = torch.cat(
        (tip[0, :, :2] - t[0, :, 8:10], (yaw - target)[:, None]), 1
    ) / t.new_tensor([0.022, 0.025, math.radians(23)])
    reach = (
        torch.exp(-0.5 * dif.square())
        + 0.6 * torch.exp(-4 * dif.square())
        - 0.07 * dif.square()
    ).mean(1)
    side = env.shape[:, 0]
    measured = t[CLOSE, :, 6] - t[CLOSE, :, 7]
    grip = (
        0.9 * s["grasp"]
        + 0.45 * torch.exp(-((measured - side) / 0.012).square())
        + 0.7 * torch.exp(-((s["grip_force_n"] - 5.5) / 3.0).square())
        - 0.4 * torch.relu((measured - side) / 0.02)
    )
    lift = (
        ((tip[1, :, 2] - 0.060) / 0.09).clamp(-0.25, 1)
        + 0.65 * s["lift"]
        + 0.6 * (s["rim_margin_mm"] / 22).clamp(-1, 1)
    )
    center = t.new_tensor(TARGET)
    dist = (tip[2, :, :2] - center).norm(dim=1)
    carried = (t[OVER, :, 8:10] - center).norm(dim=1)
    move = (
        1
        - dist / 0.07
        + torch.exp(-(dist / 0.035).square())
        + 0.7 * torch.exp(-(dist / 0.010).square())
        + 0.65 * torch.exp(-(carried / 0.024).square()) * s["transport"]
    )
    low = tip[3, :, 2] - env.pick_z
    lower = (
        torch.exp(-((low - 0.017) / 0.009).square())
        + 0.6 * (s["aligned"] & s["lowered"])
        - 0.45 * s["collision"]
    )
    open_gap = t[OPEN, :, 6] - t[OPEN, :, 7]
    desired = (0.0065 + 0.06 * (env.shape[:, 2] - 0.095)).clamp(0.006, 0.010)
    release = (
        0.4 * ((open_gap - side) / 0.007).clamp(-2, 1)
        + 0.6 * s["detached"]
        + 1.2 * s["success"]
        + 0.85 * torch.exp(-((open_gap - side - desired) / 0.004).square())
        - 0.35 * s["collision"]
    )
    raw = torch.stack((reach, grip, lift, move, lower, release))
    times = t.new_tensor([0, 96, CLOSE, UP, OVER, LOW])[:, None]
    active = (env.abort_tick[None, :] < 0) | (times < env.abort_tick[None, :])
    return raw * raw.new_tensor([6, 2.0, 2.0, 3.0, 2.0, 2.0])[:, None] * active, active
