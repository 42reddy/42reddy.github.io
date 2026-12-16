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
    kT, xi, dt = 1.0, 20.0, 0.01                                # reduced units: energies in kT (m = 1)
    k_sim, k_tar = 1.2, 3.0                                     # V(x) = k (x^2 - 1)^2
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
        return -lag / np.log(lam[-2])                           # in frames = time units (stride 100 x dt 0.01)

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
    a.set(title="Potentials", xlabel="x", ylabel="V(x)  [kT]", ylim=(0, 6.4))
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
    c.set(title="Slowest implied timescale", xlabel="lag time [time units]", ylabel="t₂ [time units]")
    c.set_ylim(0, max(max(t_rew), max(t_ref)) * 1.45)
    c.legend(loc="upper left", fontsize=7.5)
    save(fig, "girsanov.svg")


# --------------------------------------------------------------------------- 3. FNO
def fno():
    """FlowBench results are produced in CFD_surrogate_model/eval_flowbench.py; copy the plots here."""
    src = PROJECTS / "CFD_surrogate_model" / "flowbench_results"
    for old, new in (("fields_median", "fno_fields"), ("streamlines", "fno_streamlines"),
                     ("error_vs_Re", "fno_error_re"), ("profiles", "fno_profiles")):
        shutil.copy(src / f"flowbench_{old}.png", ASSETS / f"{new}.png")
        print(f"copied assets/{new}.png")


# --------------------------------------------------------------------------- 4. Transolver
def car():
    from scipy.stats import spearmanr

    sys.path.insert(0, str(ROOT / "tools"))
    from car_model import predictions

    cases = predictions().values()
    err = np.array([c["press_l2"] for c in cases])
    vel = np.array([c["vel_l2"] for c in cases])
    cd_t = np.array([c["cd_true"] for c in cases])
    cd_p = np.array([c["cd_pred"] for c in cases])
    rho = spearmanr(cd_t, cd_p)[0]
    cd_err = np.mean(np.abs(cd_p - cd_t) / cd_t)
    print(f"car  pressure relL2 {err.mean():.4f}  velocity relL2 {vel.mean():.4f}  Cd error {cd_err:.4f}  Cd spearman {rho:.4f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw={"wspace": 0.25})
    lims = [min(cd_t.min(), cd_p.min()) * 0.97, max(cd_t.max(), cd_p.max()) * 1.03]
    a.plot(lims, lims, color=INK, lw=1, ls="--")
    a.scatter(cd_t, cd_p, s=26, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    a.set(title=f"Drag coefficient, 100 test cars   (Spearman ρ = {rho:.3f})", xlabel="from solver fields",
          ylabel="from predicted fields", xlim=lims, ylim=lims)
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
