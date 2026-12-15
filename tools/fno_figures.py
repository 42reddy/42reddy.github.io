"""FNO overview figure and solver-vs-surrogate tracer animation.

    /Applications/anaconda3/envs/chandra/bin/python tools/fno_figures.py

Writes assets/fno_overview.svg, assets/fno_tracers.gif / .webp / _still.png.
Both timings are measured here, on the CPU of this machine. The solver is timed over a short
burst and scaled to the 12 000 steps used to make the dataset. Source projects are only read.
"""
import contextlib
import io
import sys
import time

sys.dont_write_bytecode = True

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from build_figures import ASSETS, BLUE, ERR, INK, MUTED, PROJECTS, SEQ, save

P = PROJECTS / "CFD_surrogate_model"
sys.path.append(str(P))
from FNO import FNO_network          # noqa: E402
from simulation import simulation    # noqa: E402

LX, LY, DT, STEPS = 2.0, 1.0, 5e-5, 12000      # as in data_preparation.py
SOLID = "#8d8c87"


def load_case():
    """The median-error case of the ten used in Fig. 3.3, with its prediction."""
    d = np.load(P / "cylinder_cfd_dataset.npz")
    masks, vel, nu = d["masks"][-10:], d["inlet_velocities"][-10:], d["nus"][-10:]
    Y = np.stack([d["u"], d["v"]], axis=1)[-10:]
    one = np.ones((1,) + masks.shape[1:])
    X = np.stack([masks, vel[:, None, None] * one, nu[:, None, None] * one], axis=1)
    X = torch.tensor(X, dtype=torch.float32)

    model = FNO_network(3, 2, 64, 32, 10, 0.3)
    model.load_state_dict(torch.load(P / "combined_model_weights.pth", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred = model(X).numpy()
        err = np.linalg.norm((pred - Y).reshape(10, -1), axis=1) / np.linalg.norm(Y.reshape(10, -1), axis=1)
        i = int(np.argsort(err)[5])
        times = []
        for _ in range(6):
            t0 = time.perf_counter()
            model(X[i:i + 1])
            times.append(time.perf_counter() - t0)
    return dict(mask=masks[i] > 0.5, vel=float(vel[i]), nu=float(nu[i]), truth=Y[i], pred=pred[i],
                err=float(err[i]), t_fno=float(np.median(times[1:])))


def time_solver(case, steps=300):
    mask = case["mask"].astype(np.float32)
    ny, nx = mask.shape
    zero = np.zeros((ny, nx))
    with contextlib.redirect_stdout(io.StringIO()):
        t0 = time.perf_counter()
        simulation(zero, zero.copy(), zero.copy(), mask, case["vel"], case["nu"], LX / nx, LY / ny, DT, steps)
        elapsed = time.perf_counter() - t0
    return elapsed / steps * STEPS


# --------------------------------------------------------------------------- overview diagram
def overview(case, t_solver):
    fig = plt.figure(figsize=(10.5, 3.9))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 105); bg.set_ylim(0, 39); bg.axis("off")

    def image(x, y, w, h, field, cmap, title, **kw):
        ax = fig.add_axes([x / 105, y / 39, w / 105, h / 39])
        ax.imshow(field, cmap=cmap, origin="lower", aspect="auto", interpolation="bilinear", **kw)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#c9c8c2")
        bg.text(x, y + h + 0.7, title, fontsize=8, color=MUTED, va="bottom")

    def box(x, y, w, h, title, body, color="#c9c8c2", fill="#ffffff"):
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=fill, ec=color, lw=1.1))
        bg.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=8.6, weight="bold")
        bg.text(x + w / 2, y + h - 4.6, body, ha="center", va="top", fontsize=7.6, color=MUTED, linespacing=1.55)

    def arrow(a, b):
        bg.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=INK, lw=1,
                                     shrinkA=0, shrinkB=0))

    mask = case["mask"].astype(float)
    ny, nx = mask.shape
    image(1, 26.5, 17, 8.5, mask, "Greys", "Obstacle mask", vmin=0, vmax=1.6)
    image(1, 14.5, 17, 8.5, np.full((ny, nx), 0.55), SEQ, f"Inlet velocity  U = {case['vel']:.3f}", vmin=0, vmax=1)
    image(1, 2.5, 17, 8.5, np.full((ny, nx), 0.28), SEQ, f"Viscosity  ν = {case['nu']:.3f}", vmin=0, vmax=1)

    box(24, 13, 13, 13, "Lift", "two 3 × 3\nconvolutions\n3 to 32 channels")
    box(42, 8, 24, 23, "Fourier block  × 10", "", color=BLUE, fill="#f5f8fd")
    for yy, label in ((24.0, "FFT"), (19.6, "multiply low modes\nby learned weights"), (15.2, "inverse FFT")):
        bg.text(50.6, yy, label, ha="center", va="center", fontsize=7.6, linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c9c8c2", lw=0.8))
    arrow((50.6, 22.9), (50.6, 21.9))
    arrow((50.6, 17.3), (50.6, 16.3))
    bg.text(61.6, 19.6,"1 × 1\nconv", ha="center", va="center", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c9c8c2", lw=0.8))
    bg.text(54, 10.3, "add both paths, then ReLU", ha="center", fontsize=7.6, color=MUTED)
    box(71, 13, 11, 13, "Project", "1 × 1\nconvolution\n32 to 2")

    for y in (30.7, 18.7, 6.7):
        arrow((18.6, y), (23.6, 19.5 + (y - 18.7) * 0.3))
    arrow((37, 19.5), (42, 19.5))
    arrow((66, 19.5), (71, 19.5))
    arrow((82, 19.5), (86.6, 26))
    arrow((82, 19.5), (86.6, 13))

    u, v = (np.ma.masked_where(case["mask"], c) for c in case["pred"])
    lim = float(np.abs(case["pred"][1]).max())
    image(87, 22, 17, 8.5, u, SEQ.with_extremes(bad=SOLID), "Velocity u (predicted)")
    image(87, 8.5, 17, 8.5, v, plt.get_cmap("RdBu_r").with_extremes(bad=SOLID), "Velocity v (predicted)",
          vmin=-lim, vmax=lim)

    bg.text(54, 36.4, f"Surrogate: {case['t_fno']:.2f} s per case", ha="center", fontsize=10.5, weight="bold", color=BLUE)
    bg.text(54, 3.6, f"The solver it replaces: {t_solver:.0f} s per case ({STEPS:,} time steps), "
                     f"roughly {round(t_solver / case['t_fno'], -2):.0f}× longer", ha="center", fontsize=9)
    save(fig, "fno_overview.svg")


# --------------------------------------------------------------------------- tracer animation
def sample(field, x, y):
    """Bilinear interpolation of a (ny, nx) field at physical positions."""
    ny, nx = field.shape
    gx = np.clip(x / LX * (nx - 1), 0, nx - 1.001)
    gy = np.clip(y / LY * (ny - 1), 0, ny - 1.001)
    i, j = gx.astype(int), gy.astype(int)
    fx, fy = gx - i, gy - j
    return ((field[j, i] * (1 - fx) + field[j, i + 1] * fx) * (1 - fy)
            + (field[j + 1, i] * (1 - fx) + field[j + 1, i + 1] * fx) * fy)


def paths(vel, mask, seeds, h, n):
    """Streamlines sampled at equal travel time (RK2). NaN once a tracer leaves or hits the body."""
    u, v = vel
    p = np.full((n, len(seeds), 2), np.nan)
    p[0] = seeds
    alive = np.ones(len(seeds), bool)
    for k in range(1, n):
        x, y = p[k - 1, :, 0], p[k - 1, :, 1]
        x, y = np.where(alive, x, 0.0), np.where(alive, y, 0.0)
        mx, my = x + 0.5 * h * sample(u, x, y), y + 0.5 * h * sample(v, x, y)
        nx_, ny_ = x + h * sample(u, mx, my), y + h * sample(v, mx, my)
        alive &= (nx_ > 0) & (nx_ < LX) & (ny_ > 0) & (ny_ < LY)
        alive &= sample(mask.astype(float), np.nan_to_num(nx_), np.nan_to_num(ny_)) < 0.5
        p[k, alive, 0], p[k, alive, 1] = nx_[alive], ny_[alive]
    return p


def tracers(case, frames=48, period=48, tail=14):
    mask = case["mask"]
    ys = np.linspace(0.035, LY - 0.035, 24)
    seeds = np.stack([np.full_like(ys, 0.008), ys], axis=1)
    h = LX / case["vel"] / 260.0                      # a free-stream tracer crosses in 260 steps
    n = 520
    lines = [paths(case[k], mask, seeds, h, n) for k in ("truth", "pred")]
    speeds = [np.linalg.norm(case[k], axis=0) for k in ("truth", "pred")]
    vmax = speeds[0].max()
    phase = np.random.default_rng(3).integers(0, period, len(seeds))   # stagger the streams
    cmap = SEQ

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.0), dpi=110)
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.88, wspace=0.03)
    for ax, speed, title in zip(axes, speeds, ("Numerical solver", f"Neural operator  (rel. L² {case['err']:.3f})")):
        ax.imshow(np.ma.masked_where(mask, speed), extent=(0, LX, 0, LY), origin="lower",
                  cmap=cmap.with_extremes(bad=SOLID), vmin=0, vmax=vmax, alpha=0.28, interpolation="bilinear")
        ax.imshow(np.ma.masked_where(~mask, mask.astype(float)), extent=(0, LX, 0, LY), origin="lower",
                  cmap="Greys", vmin=0, vmax=1.7)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    collections = [ax.add_collection(LineCollection([], linewidths=1.7, capstyle="round")) for ax in axes]

    images = []
    for f in range(frames):
        for p, speed, col in zip(lines, speeds, collections):
            segs, colors = [], []
            for s in range(len(seeds)):
                for head in range((f + phase[s]) % period, n, period):
                    seg = p[max(head - tail, 0):head + 1, s]
                    seg = seg[~np.isnan(seg[:, 0])]
                    if len(seg) < 2:
                        continue
                    local = sample(speed, seg[:, 0], seg[:, 1]) / vmax
                    for k in range(len(seg) - 1):
                        segs.append(seg[k:k + 2])
                        rgba = list(cmap(0.35 + 0.65 * float(np.clip(local[k], 0, 1))))
                        rgba[3] = (k + 1) / (len(seg) - 1)       # fading tail
                        colors.append(rgba)
            col.set_segments(segs)
            col.set_color(colors)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)

    images[0].save(ASSETS / "fno_tracers_still.png")
    images[0].save(ASSETS / "fno_tracers.webp", save_all=True, append_images=images[1:], duration=60, loop=0, quality=86)
    gif = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in images]
    gif[0].save(ASSETS / "fno_tracers.gif", save_all=True, append_images=gif[1:], duration=60, loop=0, optimize=True)
    for name in ("fno_tracers.webp", "fno_tracers.gif"):
        print(f"wrote assets/{name}  {(ASSETS / name).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    case = load_case()
    t_solver = time_solver(case)
    print(f"case relL2 {case['err']:.4f}  U {case['vel']:.3f}  nu {case['nu']:.3f}  "
          f"FNO {case['t_fno']:.3f} s  solver {t_solver:.1f} s  ratio {t_solver / case['t_fno']:.0f}")
    overview(case, t_solver)
    tracers(case)
