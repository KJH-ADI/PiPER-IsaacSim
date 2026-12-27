"""Run with the Isaac Sim Python wrapper, on CPU without constructing a simulation."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "Kit PyTorch required")
class Policy(unittest.TestCase):
    def test_bilateral_and_failure_codes(self):
        from evaluation.judge import judge

        hold = torch.tensor([0.080, 0.040]).repeat(49, 7, 1)
        rise = torch.full((48, 7), 0.08)
        final = torch.tensor([0.30, -0.13, 0.08]).repeat(7, 1)
        forces = torch.ones(9, 7, 2)
        hold[-1, 1, 0] = 0.04
        forces[-1, 2, 0] = 0  # final sample mandatory even after eight valid samples
        final[3, 0] += 0.04
        hold[0, 4, 0] = 0.068
        forces[0:2, 5, 1] = 0
        hold[:, 6, 1] = 0.023
        result = judge(hold, rise, final, torch.zeros(7), forces)
        self.assertEqual(result["code"].tolist(), [0, 1, 2, 3, 4, 2, 2])
        self.assertEqual(result["success"].sum(), 1)

    def test_actor_update(self):
        from training.ppo import Agent

        torch.manual_seed(3)
        agent = Agent(11)
        opt = torch.optim.Adam(agent.parameters(), lr=0.003)
        data = []
        before = agent.actor[0][-1].weight.detach().clone()
        with torch.no_grad():
            for i in range(3):
                x = torch.randn(16, 11)
                dist = agent.dist(x, i)
                a = dist.sample()
                data.append((x, a, dist.log_prob(a), agent.critic[i](x).flatten()))
        kl = agent.update(opt, data, torch.rand(4, 16))
        self.assertTrue(0 <= kl < 10)
        self.assertFalse(torch.equal(before, agent.actor[0][-1].weight))
