from pathlib import Path
import sys

root = Path.cwd()
folder = root / ".runtime" / "test"
folder.mkdir(exist_ok=True, parents=True)
sys.argv = sys.argv[:1]
from isaaclab.app import AppLauncher

app = AppLauncher(
    headless=True, kit_args=f"--portable-root {root}/.runtime/kit-lab"
).app
try:
    from training.lift import PiperLift
    import torch

    env = PiperLift(folder, 8, 1)
    env.offsets = torch.linspace(-0.009, 0.009, 8, device=env.device)
    print("RESET", env.reset()[0]["policy"], flush=True)
    env.record = True
    for a in (
        env.offsets / 0.016,
        torch.ones_like(env.offsets) * 0.69,
        torch.ones_like(env.offsets) * 0.95,
        torch.zeros_like(env.offsets),
    ):
        obs, r, d, t, info = env.step(a[:, None])
        print("STEP", r, d, env.trace[-1][0], flush=True)
    print("JUDGE", env.stats, flush=True)
    env.close()
except BaseException:
    import traceback

    traceback.print_exc()
    sys.exit(1)
finally:
    app.close()
