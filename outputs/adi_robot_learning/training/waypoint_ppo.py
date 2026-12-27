"""Six decision, nine continuous controls. Grouped PPO on a fixed-horizon SMDP."""

from math import radians
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from evaluation.placement import PHASES, TICKS, TRAY_X, TRAY_Y

RANGE = (0.040, 0.045, radians(40))
METHODS = (
    "policy",
    "initial",
    "mask_xy",
    "mask_yaw",
    "mask_pose",
    "zero_transfer",
    "zero_release",
    "constant",
    "geometry",
)
DECISIONS = {0: (0, 1, 2), 2: (3, 4), 3: (4, 5), 5: (3, 4), 8: (3, 4, 6), 9: (3, 4)}
SIZES = (3, 1, 1, 2, 1, 1)
LABELS = ("reach", "grasp", "lift", "move", "lower", "release")
ACTION_KEYS = (
    "align_x",
    "align_y",
    "align_yaw",
    "grip",
    "height",
    "move_x",
    "move_y",
    "lower",
    "open",
)
GAMMA = 0.65
SCHEMA = "piper-xy-yaw-place-1"


def positions(n, split, seed=0, step=0, variation="xy_yaw"):
    # Independent random streams. Evaluation episodes never depend on training history.
    domain = {"train": 1, "development": 2, "probe": 3, "test": 4}[split]
    if split == "development":
        seed = step = 0
    rng = np.random.default_rng(np.random.SeedSequence([20261226, domain, seed, step]))
    xyz = rng.uniform(-1, 1, (n, 3)) * np.array(RANGE)
    if split == "train":
        if variation in ("fixed", "yaw"):
            xyz[:, :2] = 0
        if variation in ("fixed", "xy"):
            xyz[:, 2] = 0
    return xyz.astype(np.float32)


def feed(size, out):
    net = nn.Sequential(nn.Linear(size, 32), nn.Tanh(), nn.Linear(32, out))
    nn.init.orthogonal_(net[-1].weight, 0.005 if out > 1 else 0.01)
    nn.init.zeros_(net[-1].bias)
    return net


def reference(i, x, aligned=True, near=True):
    # Hand-authored, evaluation only. No action labels or copied poses in PPO.
    y = x.new_zeros((len(x), SIZES[list(DECISIONS).index(i)]))
    if i == 0 and aligned:
        y[:] = x[:, :3] * x.new_tensor([0.040 / 0.055, 0.045 / 0.060, 40 / 48])
    elif i == 2:
        y[:, 0] = 0.68
    elif i == 3:
        y[:, 0] = 0.84
    elif i == 5:
        y[:, 1] = (0.13 - 0.015) / 0.175
    elif i == 8:
        y[:, 0] = 0.9 if near else 0.55
    elif i == 9:
        y[:, 0] = 0.77
    return y


def signals(env, cfg):
    """Task-space shaping using actual poses/contacts at the decision boundaries."""
    t, s = env.trace, env.stats
    n = env.num_envs
    stages = [1, 2, 5, 8, 9]
    arms = t[[j * TICKS for j in stages], :, :6]
    xyz, r, _ = env.solver.fk(arms.reshape(-1, 6).cpu().numpy().astype(np.float64))
    tips = t.new_tensor(xyz).reshape(len(stages), n, 3)
    yaw = t.new_tensor(np.arctan2(-r[:n, 0, 0], r[:n, 1, 0]))
    before = t[0, :, 8:10]
    center = before.new_tensor([TRAY_X, TRAY_Y])
    err = tips[0, :, :2] - before
    angle = yaw - env.spawns[:, 2]
    normed = torch.cat(
        (err / err.new_tensor([0.027, 0.030]), (angle / radians(26))[:, None]), 1
    )
    reach = (
        torch.exp(-0.5 * normed.square())
        + 0.5 * torch.exp(-4 * normed.square())
        - 0.06 * normed.square()
    ).mean(1)
    f = s["grip_force_n"]
    gap = t[3 * TICKS, :, 6] - t[3 * TICKS, :, 7]
    grip = (
        s["grasp"].float() * 0.7
        + 0.5 * (1 - ((gap - 0.04).abs() / 0.025).clamp_max(1))
        + 0.5 * torch.exp(-((f - 5) / 3).square())
    )
    up = (tips[2, :, 2] - 0.06) / 0.085
    lift = (
        up.clamp(-0.2, 1)
        + 0.6 * s["lift"].float()
        + 0.35 * (s["rim_margin_mm"] / 30).clamp(0, 1)
    )
    dist = (tips[3, :, :2] - center).norm(dim=1)
    carried = (t[8 * TICKS, :, 8:10] - center).norm(dim=1)
    move = (
        1
        - dist / 0.09
        + torch.exp(-(dist / 0.035).square())
        + 0.8 * torch.exp(-(carried / 0.035).square()) * s["transport"]
    )
    # Prefer a gentle low release, leaving room for the fingers to avoid the floor.
    lower = (
        torch.exp(-((tips[4, :, 2] - 0.049) / 0.025).square())
        + 0.4 * (s["aligned"] & s["lowered"]).float()
        - 0.35 * s["collision"].float()
    )
    open_gap = t[10 * TICKS, :, 6] - t[10 * TICKS, :, 7]
    release = (
        ((open_gap - 0.04) / 0.028).clamp(-1, 1)
        + 0.5 * s["detached"].float()
        + 1.5 * s["success"].float()
    )
    if env.version != "piper-place-v1":
        # Concentrate credit on the narrow landing corridor and a near-floor opening.
        move = (
            move
            + 0.65 * torch.exp(-(dist / 0.014).square())
            - 0.65 * s["collision"].float()
        )
        desired_z = 0.030 if env.version == "piper-place-v3" else 0.026
        lower = (
            torch.exp(-((tips[4, :, 2] - desired_z) / 0.014).square())
            + 0.6 * (s["aligned"] & s["lowered"]).float()
            - 0.4 * s["collision"].float()
        )
        if env.version == "piper-place-v3":
            release = (
                ((open_gap - 0.04) / 0.016).clamp(-1, 1)
                + 0.5 * s["detached"].float()
                + 1.5 * s["success"].float()
                + 0.4 * torch.exp(-((open_gap - 0.056) / 0.005).square())
            )
        else:
            release = release + 0.4 * torch.exp(-((open_gap - 0.066) / 0.009).square())
    raw = torch.stack([reach, grip, lift, move, lower, release])
    weight = raw.new_tensor(
        [4 * cfg["reach"], cfg["grasp"], cfg["lift"] * 0.5, 3.0, 1.5, 1.5]
    )
    return raw, raw * weight[:, None]


class PlaceAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.noise = 1.0
        self.actor = nn.ModuleList(
            feed(len(columns), width)
            for columns, width in zip(DECISIONS.values(), SIZES)
        )
        self.value = nn.ModuleList(feed(7, 1) for _ in SIZES)
        self.logstd = nn.ParameterList(
            nn.Parameter(torch.full((dim,), -0.83)) for dim in SIZES
        )

    def dist(self, j, x):
        cols = tuple(DECISIONS.values())[j]
        mu = self.actor[j](x[:, cols])
        return Normal(mu, self.logstd[j].clamp(-3.0, -0.25).exp() * self.noise)

    @torch.no_grad()
    def rollout(self, env, cfg, spawns, method="policy", train=False):
        if method not in METHODS or train and method != "policy":
            raise ValueError("invalid training or evaluation arm")
        env.spawns = torch.as_tensor(spawns, dtype=torch.float32, device=env.device)
        x = env.reset()[0]["policy"]
        if (
            x[:, :3] * x.new_tensor(RANGE) - env.spawns
        ).abs().max() > 0.0001 or not torch.isfinite(x).all():
            raise RuntimeError("reset pose mismatch")
        batch = []
        actions = []
        for i in range(len(PHASES)):
            a = x.new_zeros((env.num_envs, 3))
            if i in DECISIONS:
                j = len(batch)
                if i == 0 and method.startswith("mask_"):
                    x = x.clone()
                    if method in ("mask_pose", "mask_xy"):
                        x[:, :2] = 0
                    if method in ("mask_pose", "mask_yaw"):
                        x[:, 2] = 0
                d = self.dist(j, x)
                latent = d.sample() if train else d.mean
                chosen = latent.tanh()
                if method in ("constant", "geometry"):
                    chosen = reference(
                        i, x, method == "geometry", env.version != "piper-place-v1"
                    )
                if (method == "zero_transfer" and i == 5) or (
                    method == "zero_release" and i == 9
                ):
                    chosen = torch.zeros_like(chosen)
                a[:, : SIZES[j]] = chosen
                actions.append(chosen)
                batch.append(
                    (
                        x,
                        latent,
                        d.log_prob(latent).sum(1),
                        self.value[j](x[:, :7]).flatten(),
                    )
                )
            obs, _, term, trunc, _ = env.step(a)
            x = obs["policy"]
        raw, rewards = signals(env, cfg)
        if (
            not term.all()
            or trunc.any()
            or not all(
                torch.isfinite(v).all()
                for v in (env.trace, env.loads, env.velocity, rewards)
            )
        ):
            raise RuntimeError("invalid physical rollout")
        return batch, torch.cat(actions, 1), raw, rewards

    def update(self, opt, data, rewards):
        returns = torch.zeros_like(rewards)
        acc = torch.zeros_like(rewards[0])
        for j in reversed(range(len(SIZES))):
            acc = rewards[j] + GAMMA * acc
            returns[j] = acc
        mini = []
        for j, (x, a, logp, v) in enumerate(data):
            adv = returns[j] - v
            mini.append(
                (x, a, logp, (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6))
            )
        for epoch in range(6):
            terms = []
            kl = []
            for j, (x, a, lp, adv) in enumerate(mini):
                d = self.dist(j, x)
                lr = d.log_prob(a).sum(1) - lp
                ratio = lr.exp()
                pi = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                value = (self.value[j](x[:, :7]).flatten() - returns[j]).square().mean()
                kl.append(((ratio - 1) - lr).detach().mean())
                terms.append(pi + 0.1 * value - 0.001 * d.entropy().mean())
            mean_kl = torch.stack(kl).mean()
            if mean_kl > 0.032:
                break
            opt.zero_grad(set_to_none=True)
            torch.stack(terms).sum().backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        return float(mean_kl)
