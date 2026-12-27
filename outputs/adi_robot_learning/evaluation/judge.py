"""Frozen v2. Ground truth is only used for scoring. No mutable reward configuration."""

import torch


def judge(hold, rise, final, offsets, loads):
    z, gap = hold.unbind(-1)
    stable = (z.amin(0) >= 0.070) & ((z.amax(0) - z.amin(0)) < 0.008)
    captive = (gap.amin(0) > 0.029) & (gap.amax(0) < 0.049)
    close = ((final[:, 0] - 0.3).abs() < 0.035) & (
        (final[:, 1] + 0.13 - offsets).abs() < 0.035
    )
    bilateral = (loads.amin(2) > 0.02).float().mean(0)
    loaded = (bilateral >= 0.8) & (loads[-1].amin(1) > 0.02)
    success = stable & captive & close & loaded
    peaked = torch.maximum(rise.amax(0), z.amax(0)) >= 0.07
    drop = peaked & (z[-1] < 0.055)
    code = torch.where(
        success,
        0,
        torch.where(
            drop,
            1,
            torch.where((~captive) | (~loaded), 2, torch.where(~close, 3, 4)),
        ),
    )
    return dict(
        contact_fraction=bilateral,
        min_force=loads.amin(2).mean(0),
        success=success,
        drop=drop,
        code=code,
        height=z[-1],
        min_height=z.amin(0),
        gap=gap[-1],
    )
