"""Regenerate every figure in assets/ from the sibling project folders.

    /Applications/anaconda3/envs/chandra/bin/python tools/build_figures.py [girsanov fno car md]

Source projects are only read. With no arguments all figures are built.
"""
import json
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # keep __pycache__ out of the source projects

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT.parent
ASSETS = ROOT / "assets"

INK, MUTED, GRID = "#14171c", "#6b6f76", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f7fc", "#b7d0f0", "#6ea3e3", "#2a78d6", "#184f95", "#0b2a54"])
ERR = LinearSegmentedColormap.from_list("seq_orange", ["#fdf6f2", "#f8c9b1", "#f09267", "#eb6834", "#a8401a", "#5a1f0a"])
DIV = LinearSegmentedColormap.from_list("div", ["#104a8e", "#2a78d6", "#a9c6ea", "#e9e8e4", "#f0b4a4", "#d6452f", "#8c2415"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#b9b8b3",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "savefig.dpi": 220, "svg.fonttype": "path",
})


def save(fig, name):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote assets/" + name)


# --------------------------------------------------------------------------- 1. Girsanov
def girsanov():
    """Overdamped Langevin, double well. Simulate a low barrier, reweight to a high one,
    check against a direct simulation of the high barrier."""
    kT, xi, dt = 0.001 * 8.314462618 * 300, 50.0, 0.01          # kJ/mol, 1/ps, ps (m = 1)
    k_sim, k_tar = 3.0, 7.5                                     # V(x) = k (x^2 - 1)^2
    sigma = np.sqrt(2 * kT / xi)
    grad = lambda x, k: 4 * k * x * (x * x - 1)

    def run(k, reweight_to=None, walkers=2000, frames=2000, stride=100, seed=0):
        rng = np.random.default_rng(seed)
        x = np.where(np.arange(walkers) % 2, 1.0, -1.0)
        logw = np.zeros(walkers)
        X = np.empty((frames, walkers), np.float32)
        L = np.empty((frames, walkers))
        for f in range(frames):
            for _ in range(stride):
                eta = rng.standard_normal(walkers)
                if reweight_to is not None:                     # Girsanov factor for this step
                    delta = np.sqrt(dt) / (xi * sigma) * (grad(x, reweight_to) - grad(x, k))
                    logw -= eta * delta + 0.5 * delta ** 2
                x = x - grad(x, k) / xi * dt + sigma * np.sqrt(dt) * eta
            X[f], L[f] = x, logw
        return X, L

    edges = np.linspace(-1.9, 1.9, 41)
    mid = 0.5 * (edges[1:] + edges[:-1])
    n = len(mid)

    def msm(X, lag, L=None):
        s = np.clip(np.digitize(X, edges) - 1, 0, n - 1)
        a, b = s[:-lag].ravel(), s[lag:].ravel()
        w = None
        if L is not None:
            x0 = X[:-lag]
            start = np.exp(-(k_tar - k_sim) * (x0 ** 2 - 1) ** 2 / kT)
            w = (start * np.exp(L[lag:] - L[:-lag])).ravel()
        C = np.bincount(a * n + b, weights=w, minlength=n * n).reshape(n, n).astype(float)
        C = C + C.T
        keep = C.sum(1) > 0
        C = C[np.ix_(keep, keep)]
        lam = np.sort(np.linalg.eigvals(C / C.sum(1, keepdims=True)).real)
        return -lag / np.log(lam[-2])                           # in frames = ps (stride 100 x 0.01 ps)

    X, L = run(k_sim, reweight_to=k_tar)
    X_ref, _ = run(k_tar, seed=1)

    lags = np.array([2, 4, 6, 8, 12, 16, 20, 25, 30])
    t_sim = [msm(X, l) for l in lags]
    t_rew = [msm(X, l, L) for l in lags]
    t_ref = [msm(X_ref, l) for l in lags]
    print("girsanov  lags", lags.tolist())
    for nm, t in (("simulated", t_sim), ("reweighted", t_rew), ("direct", t_ref)):
        print(f"  t2 {nm:10s}", np.round(t, 1).tolist())

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw={"wspace": 0.32})
    xs = np.linspace(-1.65, 1.65, 300)
    a.plot(xs, k_sim * (xs ** 2 - 1) ** 2, color=ORANGE, label="simulated")
    a.plot(xs, k_tar * (xs ** 2 - 1) ** 2, color=BLUE, label="target")
    a.set(title="Potentials", xlabel="x", ylabel="V(x)  [kJ/mol]", ylim=(0, 16))
    a.legend(loc="upper center")

    h_sim, _ = np.histogram(X, edges, density=True)
    w0 = np.exp(-(k_tar - k_sim) * (X ** 2 - 1) ** 2 / kT)
    h_rew, _ = np.histogram(X, edges, weights=w0, density=True)
    boltz = np.exp(-k_tar * (xs ** 2 - 1) ** 2 / kT)
    boltz /= np.trapezoid(boltz, xs)
    b.plot(mid, h_sim, color=ORANGE, label="simulated")
    b.plot(mid, h_rew, "o", color=BLUE, ms=4, label="reweighted")
    b.plot(xs, boltz, color=INK, lw=1, label="Boltzmann (target)")
    b.set(title="Stationary density", xlabel="x", ylim=(0, 1.35))
    b.legend(loc="upper center", fontsize=7.5)

    c.plot(lags, t_sim, "o-", color=ORANGE, ms=4, label="simulated")
    c.plot(lags, t_rew, "o-", color=BLUE, ms=4, label="reweighted")
    c.plot(lags, t_ref, "--", color=INK, lw=1.2, label="direct target run")
    c.set(title="Slowest implied timescale", xlabel="lag time [ps]", ylabel="t₂ [ps]")
    c.set_ylim(0, max(max(t_rew), max(t_ref)) * 1.45)
    c.legend(loc="upper left", fontsize=7.5)
    save(fig, "girsanov.svg")


# --------------------------------------------------------------------------- 3. FNO
def fno():
    import torch
    P = PROJECTS / "CFD_surrogate_model"
    sys.path.append(str(P))
    from FNO import FNO_network

    d = np.load(P / "cylinder_cfd_dataset.npz")
    N, H, W = d["u"].shape
    one = np.ones((1, H, W))
    X = np.stack([d["masks"], d["inlet_velocities"][:, None, None] * one, d["nus"][:, None, None] * one], axis=1)[-10:]
    Y = np.stack([d["u"], d["v"]], axis=1)[-10:]

    model = FNO_network(3, 2, 64, 32, 10, 0.3)
    model.load_state_dict(torch.load(P / "combined_model_weights.pth", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X, dtype=torch.float32)).numpy()

    err = np.linalg.norm((pred - Y).reshape(10, -1), axis=1) / np.linalg.norm(Y.reshape(10, -1), axis=1)
    pooled = np.linalg.norm(pred - Y) / np.linalg.norm(Y)
    order = np.argsort(err)
    picks = [("best", order[0]), ("median", order[len(order) // 2]), ("worst", order[-1])]
    print(f"fno  pooled relL2 {pooled:.4f}  per-case best {err.min():.4f} median {np.median(err):.4f} worst {err.max():.4f}")

    # one figure per velocity component, same three cases (ranked by the error on both together)
    for c, (name, out) in enumerate((("u", "fno_fields.png"), ("v", "fno_fields_v.png"))):
        signed = name == "v"                       # v changes sign, so it gets a diverging map about zero
        fig, axes = plt.subplots(3, 3, figsize=(10.5, 5.2), gridspec_kw={"wspace": 0.04, "hspace": 0.08})
        for row, (label, i) in enumerate(picks):
            solid = d["masks"][-10:][i] > 0.5
            truth, guess = Y[i, c], pred[i, c]
            diff = np.abs(guess - truth)
            own = np.linalg.norm(guess - truth) / np.linalg.norm(truth)
            vmax = np.abs(truth).max()
            lo, cmap = (-vmax, DIV) if signed else (0, SEQ)
            print(f"fno  {name} {label:6s} relL2 {own:.4f}  max error / row max {diff[~solid].max() / vmax:.2f}")
            panels = ((truth, cmap, lo, vmax), (guess, cmap, lo, vmax), (diff, ERR, 0, 0.25 * vmax))
            for col, (field, cm, low, hi) in enumerate(panels):
                ax = axes[row, col]
                im = ax.imshow(np.ma.masked_where(solid, field), cmap=cm.with_extremes(bad="#8d8c87"),
                               vmin=low, vmax=hi, origin="lower", interpolation="bilinear")
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
                if row == 0:
                    ax.set_title([f"Solver  {name}", f"FNO  {name}", f"Error  |Δ{name}|"][col])
                if row == 2 and col in (1, 2):
                    box = ax.get_position()
                    cax = fig.add_axes([box.x0 + 0.2 * box.width, box.y0 - 0.035, 0.6 * box.width, 0.022])
                    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
                    cb.outline.set_visible(False)
                    if col == 2:
                        cb.set_ticks([0, hi]); cb.set_ticklabels(["0", "25 % of row max"])
                    elif signed:
                        cb.set_ticks([low, 0, hi]); cb.set_ticklabels(["−row max", "0", "+row max"])
                    else:
                        cb.set_ticks([0, hi]); cb.set_ticklabels(["0", "row max"])
                if col == 0:
                    ax.set_ylabel(f"{label}\nrel. L² {own:.3f}", rotation=0, ha="right", va="center", labelpad=8)
            # one colour scale per row, so rows are not comparable in absolute terms
        save(fig, out)


# --------------------------------------------------------------------------- 4. GeoTransolver
def car():
    import torch
    P = PROJECTS / "GeoTransolver"
    sys.path.insert(0, str(P))   # must win over CFD_surrogate_model/train.py
    from geotransolver import GeoTransolver
    from shapenet_car_dataset import ShapeNetCarDataset
    from eval_visualize import compute_case_aero, predict_case, relative_l2
    from train import (DIM, DEPTH, HEADS, DIM_HEAD, NUM_SLICES, MLP_RATIO, DROPOUT,
                       LOCAL_RADII, LOCAL_NEIGHBORS, LOCAL_HIDDEN)
    from scipy.stats import spearmanr

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = P / "data/cache"
    manifest = json.loads((cache / "manifest.json").read_text())
    model = GeoTransolver(space_dim=3, geom_dim=4, cond_dim=None, out_channels=4, num_constants=None,
                          dim=DIM, depth=DEPTH, heads=HEADS, dim_head=DIM_HEAD, num_slices=NUM_SLICES,
                          mlp_ratio=MLP_RATIO, dropout=DROPOUT, local_radii=LOCAL_RADII,
                          local_neighbors=LOCAL_NEIGHBORS, local_hidden=LOCAL_HIDDEN)
    ck = torch.load(P / "checkpoints/GeoTransolver_Shapenetcar.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    stats = dict(np.load(P / "checkpoints/norm_stats.npz"))
    ds = ShapeNetCarDataset(cache, case_ids=manifest["test_ids"], stats=stats)

    err, cd_t, cd_p = [], [], []
    for i, cid in enumerate(ds.case_ids):
        pred = predict_case(model, ds, i, device)
        raw = np.load(cache / f"{cid}.npz")
        m = raw["mask"].astype(bool)
        err.append(relative_l2(pred[m, 3], raw["target"][m, 3]))
        aero = compute_case_aero(raw["pos"], raw["features"], raw["target"], pred, m)
        cd_t.append(aero["Cd_gt"]); cd_p.append(aero["Cd_pred"])
    err, cd_t, cd_p = np.array(err), np.array(cd_t), np.array(cd_p)
    rho = spearmanr(cd_t, cd_p).correlation
    print(f"car  params {sum(p.numel() for p in model.parameters()):,}  pressure relL2 {err.mean():.4f}  Cd spearman {rho:.4f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw={"wspace": 0.25})
    lims = [min(cd_t.min(), cd_p.min()) * 0.97, max(cd_t.max(), cd_p.max()) * 1.03]
    a.plot(lims, lims, color=INK, lw=1, ls="--")
    a.scatter(cd_t, cd_p, s=26, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    a.set(title=f"Drag coefficient, 100 test cars   (Spearman ρ = {rho:.3f})", xlabel="from solver pressure",
          ylabel="from predicted pressure", xlim=lims, ylim=lims)
    b.hist(err, bins=20, color=BLUE, rwidth=0.9)
    b.axvline(err.mean(), color=INK, lw=1, ls="--")
    b.annotate(f"mean {err.mean():.3f}", (err.mean(), b.get_ylim()[1] * 0.92), xytext=(5, 0), textcoords="offset points")
    b.set(title="Surface-pressure error per car", xlabel="relative L²", ylabel="cars")
    save(fig, "car_stats.svg")


# the MD figures are built by md_figures.py


if __name__ == "__main__":
    jobs = {"girsanov": girsanov, "fno": fno, "car": car}
    for name in sys.argv[1:] or jobs:
        jobs[name]()
