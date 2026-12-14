"""Invariance and equivariance plot for the GATr model (assets/gatr_equivariance.svg).

    /Applications/anaconda3/envs/chandra/bin/python tools/gatr_equivariance.py

Both are properties of the architecture, so the models have random weights and float32
arithmetic. Test crystals are random 8-atom clusters; each curve is a median over several.

Top row, scalar output (invariance):          |f(g x) - f(x)|      / |f(x)|
Bottom row, multivector features (equivariance): |f(g x) - g f(x)| / |g f(x)|
"""
import sys
import warnings

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True

import matplotlib.pyplot as plt
import numpy as np
import torch

from build_figures import BLUE, MUTED, ORANGE, PROJECTS, save

sys.path.insert(0, str(PROJECTS / "GATr_MaterialsProject"))
import test_equivariance as t
from pga import point_to_mv

GREEN = "#1baa8b"
FLOOR = 1e-9            # exact zeros (no transformation) would fall off a log axis
SEEDS = range(6)
AXIS = torch.tensor([0.48, -0.6, 0.64])          # rotation axis and shift direction
DIRECTION = torch.tensor([0.6, -0.48, 0.64])


class CoordinateMLP(torch.nn.Module):
    """Ordinary network on raw coordinates: the baseline without any built-in symmetry."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = torch.nn.Sequential(torch.nn.Linear(10, 64), torch.nn.SiLU(), torch.nn.Linear(64, 24))

    @torch.no_grad()
    def forward(self, xyz, features):
        return self.net(torch.cat([xyz, features], dim=1)).mean(dim=0, keepdim=True)


def main():
    gatr, mlp = t.property_model(), CoordinateMLP()
    crystals = [t.crystal(seed=s) for s in SEEDS]

    def embed(x, f):
        return t.embed(gatr, x, f)

    def median(values):
        return np.maximum(np.median(values, axis=0), FLOOR)

    def nudge(x):
        y = x.clone()
        y[0] += torch.tensor([0.3, -0.3, 0.26])        # one atom, 0.5 angstrom
        return y

    angles = np.linspace(0, 2 * np.pi, 49)
    shifts = np.linspace(0, 10, 41)
    rotors = [t.rotor(float(a), AXIS) for a in angles]
    translators = [t.translator(float(d) * DIRECTION) for d in shifts]

    def moved(versor, x):
        """Coordinates after the motion, read back from the transformed points."""
        points = t.act(versor, point_to_mv(x))
        return torch.stack([-points[:, 13], points[:, 12], -points[:, 11]], dim=1) / points[:, 14:15]

    one_atom = np.median([t.relative(embed(x, f), embed(nudge(x), f)) for x, f in crystals])
    columns = (("rotation", np.degrees(angles), rotors, "angle (degrees)"),
               ("translation", shifts, translators, "shift (Å)"))

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True, sharex="col",
                             gridspec_kw={"wspace": 0.06, "hspace": 0.22})
    for column, (name, x_values, versors, label) in enumerate(columns):
        top, bottom = axes[0, column], axes[1, column]
        for model, colour, legend in ((mlp, ORANGE, "MLP on coordinates"), (embed, BLUE, "GATr")):
            curve = median([[t.relative(model(x, f), model(moved(u, x), f)) for u in versors]
                            for x, f in crystals])
            top.plot(x_values, curve, color=colour, label=legend)
            print(f"invariance, {name}, {legend}: max {curve.max():.1e}")
        top.axhline(one_atom, color=MUTED, lw=1.2, ls="--", label="GATr, one atom moved 0.5 Å")

        pairs = np.array([[t.equivariance_error(gatr, x, f, u) for u in versors] for x, f in crystals])
        error, change = median(pairs[..., 0]), median(pairs[..., 1])
        bottom.plot(x_values, change, color=GREEN, label="change of the features")
        bottom.plot(x_values, error, color=BLUE, label="equivariance error")
        print(f"equivariance, {name}: max error {error.max():.1e}, features change up to {change.max():.1e}")

        top.set_title(f"Predicted property under {name}")
        bottom.set_title(f"Multivector features under {name}")
        bottom.set_xlabel(label)
    axes[1, 0].set_xticks([0, 90, 180, 270, 360])
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylim(FLOOR, 30)
    axes[0, 0].set_ylabel("invariance error")
    axes[1, 0].set_ylabel("relative difference")
    axes[0, 0].legend(loc="center", fontsize=8)
    axes[1, 0].legend(loc="center", fontsize=8)
    save(fig, "gatr_equivariance.svg")


if __name__ == "__main__":
    main()
