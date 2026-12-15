"""Run the trained Transolver (GeoTransolver/train_official.py) on the 100 test cars."""
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch

GEO = Path(__file__).resolve().parents[2] / "GeoTransolver"
sys.path.insert(0, str(GEO))

import train_official as t


def rel_l2(pred, true):
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))


@lru_cache(maxsize=1)
def predictions():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    stats = dict(np.load(GEO / "data/official/stats.npz"))
    model = t.build_model()
    model.load_state_dict(torch.load(GEO / "checkpoints/official/last.pt", map_location="cpu")["model"])
    model.to(device).eval()
    folder = GEO / "data/official/test"
    names = [p.stem for p in sorted(folder.glob("*.npz"))]
    out = {}
    for name, case in zip(names, t.load_split(folder, stats)):
        with torch.no_grad():
            pred = model(case["x"].to(device)[None])[0].cpu().numpy() * stats["y_std"] + stats["y_mean"]
        true = case["y"].numpy() * stats["y_std"] + stats["y_mean"]
        surf = case["surf"].numpy()
        pos = case["x"].numpy()[:, :3] * (stats["x_std"][:3] + 1e-8) + stats["x_mean"][:3]
        out[name] = dict(
            pos=pos, surf=surf, true=true, pred=pred, faces=case["grid_cells"],
            press_l2=rel_l2(pred[surf, 3], true[surf, 3]),
            vel_l2=rel_l2(pred[~surf, :3], true[~surf, :3]),
            cd_true=float(t.drag(case, pos[surf], true[surf, 3], true[surf, :3])),
            cd_pred=float(t.drag(case, pos[surf], pred[surf, 3], pred[surf, :3])),
        )
    return out
