"""Parity plot for a GATr formation-energy model trained with the current code (full_model.pt,
written by pretraining.py). Checkpoints from before the equivariance fix cannot be loaded.

Two ways to get the true formation energies:

1. Your pretraining set (gives an honest held-out split, preferred):
     python tools/gatr_parity.py --mp-data /path/to/mp_data.pt
   Uses the 10 % validation slice of pretraining.py (random.seed(42) shuffle, last 10 %).
   This is held out only if mp_data.pt is the same file the model was trained on.

2. Download them for the 3,196 crystals of piezo_processed_data (needs network and a
   Materials Project API key in the MP_API_KEY environment variable):
     MP_API_KEY=... python tools/gatr_parity.py
   Many of these were probably in the pretraining set, so this is NOT a held-out score.
   The plot says so.

Writes assets/gatr_parity.svg and prints the numbers. The source project is only read.
"""
import argparse
import contextlib
import io
import json
import os
import random
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True

import matplotlib.pyplot as plt
import numpy as np
import torch

from build_figures import BLUE, INK, PROJECTS, ROOT, save

SOURCE = PROJECTS / "GATr_MaterialsProject"


def load_model(checkpoint):
    sys.path.insert(0, str(SOURCE))
    with contextlib.redirect_stdout(io.StringIO()):
        from GATr import GATrModel
    if not checkpoint.exists():
        sys.exit(f"{checkpoint} not found. Retrain with pretraining.py first.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "encoder.blocks.0.attn.distance_weight" not in state:
        sys.exit(f"{checkpoint} was trained before the equivariance fix. Retrain with pretraining.py.")
    heads = state["encoder.blocks.0.attn.distance_weight"].numel()
    mv = state["encoder.mv_input_proj.w"].shape[1]
    scalars = state["encoder.s_input_proj.weight"].shape[0]
    layers = len({k.split(".")[2] for k in state if k.startswith("encoder.blocks.")})
    with contextlib.redirect_stdout(io.StringIO()):
        model = GATrModel(mv, scalars, heads, layers, n_tasks=state["head.mlp.3.bias"].numel())
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def predict(model, graphs, stats, batch_size=32):
    from torch_geometric.loader import DataLoader
    out = [model(b.node_mvs, b.x, b.batch, b.edge_index) for b in DataLoader(graphs, batch_size=batch_size)]
    return (torch.cat(out) * stats["std"] + stats["mean"]).reshape(-1).numpy()


def from_mp_data(path):
    sys.path.insert(0, str(SOURCE))
    from pga import upgrade_graphs
    data = upgrade_graphs(torch.load(path, map_location="cpu", weights_only=False))
    random.seed(42)
    random.shuffle(data)
    graphs = data[int(len(data) * 0.9):]
    true = np.array([float(g.y.reshape(-1)[0]) for g in graphs])
    return graphs, true, "validation split of the pretraining set"


def from_download(cache):
    sys.path.insert(0, str(SOURCE))
    from GA_encoder import dict_to_pyg_data, prepare_graph_data
    entries = torch.load(SOURCE / "piezo_processed_data", map_location="cpu", weights_only=False)
    if cache.exists():
        energies = json.loads(cache.read_text())
    else:
        key = os.environ.get("MP_API_KEY")
        if not key:
            sys.exit("Set MP_API_KEY, or pass --mp-data /path/to/mp_data.pt")
        from mp_api.client import MPRester
        with MPRester(key) as mpr:
            docs = mpr.materials.summary.search(material_ids=[str(e["id"]) for e in entries],
                                                fields=["material_id", "formation_energy_per_atom"])
        energies = {str(d.material_id): d.formation_energy_per_atom for d in docs}
        cache.write_text(json.dumps(energies))
        print("cached", cache)
    kept = [e for e in entries if energies.get(str(e["id"])) is not None]
    graphs = [dict_to_pyg_data(prepare_graph_data(e)) for e in kept]
    true = np.array([energies[str(e["id"])] for e in kept])
    return graphs, true, "piezoelectric subset (not held out: overlaps pretraining data)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mp-data", type=Path)
    p.add_argument("--checkpoint", type=Path, default=SOURCE / "full_model.pt")
    p.add_argument("--cache", type=Path, default=ROOT / "tools" / "mp_formation_energies.json")
    p.add_argument("--predictions", type=Path, help="val_predictions.npz from evaluation.py; only plots")
    args = p.parse_args()

    if args.predictions:
        saved = np.load(args.predictions)
        true, pred, source = saved["true"], saved["pred"], "validation split of the pretraining set"
        mean = true.mean()
    else:
        model = load_model(args.checkpoint)             # fail early, before any download
        stats = torch.load(SOURCE / "mp_y_stats.pt", weights_only=False)
        graphs, true, source = from_mp_data(args.mp_data) if args.mp_data else from_download(args.cache)
        pred = predict(model, graphs, stats)
        mean = float(stats["mean"].reshape(-1)[0])

    error = pred - true
    mae, rmse = np.abs(error).mean(), np.sqrt((error ** 2).mean())
    r2 = 1 - (error ** 2).sum() / ((true - true.mean()) ** 2).sum()
    baseline = np.abs(true - mean).mean()
    print(f"{len(true):,} crystals, {source}")
    print(f"MAE {mae:.3f} eV/atom (predicting the training mean: {baseline:.3f}) | RMSE {rmse:.3f} | R2 {r2:.3f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.28})
    low, high = min(true.min(), pred.min()), max(true.max(), pred.max())
    a.plot([low, high], [low, high], color=INK, lw=0.8, ls="--")
    a.scatter(true, pred, s=6, color=BLUE, alpha=0.35, lw=0)
    a.set_xlim(low, high)
    a.set_ylim(low, high)
    a.set_aspect("equal")
    a.set_title(f"Formation energy, {len(true):,} crystals  (R² = {r2:.2f})")
    a.set_xlabel("Materials Project (eV/atom)")
    a.set_ylabel("GATr prediction (eV/atom)")
    b.hist(np.abs(error), bins=40, color=BLUE, ec="white", lw=0.6)
    b.axvline(mae, color=INK, lw=0.8, ls="--")
    b.text(mae, b.get_ylim()[1] * 0.95, f"  mean {mae:.3f}", va="top", fontsize=8.5)
    b.set_title("Absolute error per crystal")
    b.set_xlabel("eV/atom")
    b.set_ylabel("crystals")
    fig.text(0.5, -0.02, source, ha="center", fontsize=8, color="#6b6f76")
    save(fig, "gatr_parity.svg")


if __name__ == "__main__":
    main()
