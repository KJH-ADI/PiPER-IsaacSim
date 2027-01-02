"""Lengths in metres unless marked mm. Joint positions in degrees."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets/workcell.usdc"
CONFIG = json.loads((ROOT / "config/task.json").read_text())
HOME = np.array(CONFIG["initial_deg"], float)
START = CONFIG["start_deg"]  # IK seed
Z = CONFIG["center_z_mm"] / 1000
OPEN_MM = float(json.loads((ROOT / "config/follower.json").read_text())["opening_mm"])
if not 35 <= OPEN_MM <= 69:
    raise ValueError("Invalid 25 mm cube opening")
SIDE = CONFIG["side_mm"] / 1000
