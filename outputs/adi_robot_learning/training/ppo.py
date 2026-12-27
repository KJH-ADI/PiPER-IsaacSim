"""Small on-policy PPO. Each decision uses its own head, sharing the observation schema."""

import torch
from torch import nn
from torch.distributions import Normal


def net(size):
    return nn.Sequential(
        nn.Linear(size, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1)
    )


class Agent(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.actor = nn.ModuleList(net(size) for _ in range(3))
        self.critic = nn.ModuleList(net(size) for _ in range(3))
        self.logstd = nn.Parameter(torch.full((3,), -0.5))
        for head in self.actor:
            nn.init.orthogonal_(head[-1].weight, 0.01)
            nn.init.zeros_(head[-1].bias)

    def dist(self, x, i):
        return Normal(
            self.actor[i](x).squeeze(-1), self.logstd[i].clamp(-2.5, 0.2).exp()
        )

    @torch.no_grad()
    def collect(self, env, offsets, deterministic=False, record=False, mask_y=False):
        env.offsets = offsets
        env.record = record
        x = env.reset()[0]["policy"]
        if (
            not torch.isfinite(x).all()
            or (x[:, 7] * 0.012 - offsets).abs().max() > 0.0001
        ):
            raise RuntimeError("reset mismatch")
        data = []
        rewards = []
        for i in range(4):
            if i < 3:
                if mask_y:
                    x = x.clone()
                    x[:, 7] = 0
                d = self.dist(x, i)
                a = d.mean if deterministic else d.sample()
                data.append((x, a, d.log_prob(a), self.critic[i](x).squeeze(-1)))
            else:
                a = torch.zeros_like(offsets)
            obs, r, term, trunc, _ = env.step(a.tanh()[:, None])
            rewards.append(r.clone())
            x = obs["policy"]
        if (
            not term.all()
            or trunc.any()
            or not torch.isfinite(torch.stack(rewards)).all()
        ):
            raise RuntimeError("invalid episode")
        return data, torch.stack(rewards)

    def update(self, optimizer, data, rewards):
        # Full episodes with gamma=0.99, lambda=1. The non-action hold belongs to decision 3.
        ret = rewards[-1]
        returns = []
        for r in reversed(rewards[:-1]):
            ret = r + 0.99 * ret
            returns.insert(0, ret)
        batch = []
        for (x, a, lp, v), ret in zip(data, returns):
            adv = ret - v
            batch.append(
                (x, a, lp, (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6), ret)
            )
        for _ in range(5):
            losses = []
            kls = []
            for i, (x, a, lp, adv, ret) in enumerate(batch):
                d = self.dist(x, i)
                # log ratio computed on the latent normal, tanh Jacobian cancels.
                log_ratio = d.log_prob(a) - lp
                ratio = log_ratio.exp()
                pi = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                val = (self.critic[i](x).squeeze(-1) - ret).square().mean()
                losses.append(pi + 0.1 * val - 0.002 * d.entropy().mean())
                kls.append(((ratio - 1) - log_ratio).mean().detach())
            kl = torch.stack(kls).mean()
            if kl > 0.04:
                break
            optimizer.zero_grad(set_to_none=True)
            torch.stack(losses).sum().backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        return float(kl)
