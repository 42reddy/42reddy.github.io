"""Benzene MD: how the engine works (diagram) and the ordered start becoming a liquid (plots).

    /Applications/anaconda3/envs/chandra/bin/python tools/md_figures.py

Writes assets/md_engine.svg and assets/md_melting.svg. Data is the trajectory in
benzene_simulation/md_sim/runs/corrected (216 molecules); it is only read.
"""
import sys

sys.dont_write_bytecode = True

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch

from build_figures import BLUE, INK, MUTED, ORANGE, PROJECTS, save

BOX = 31.8
# One integrator time unit: velocities are in A per unit with KE = 0.502894 m v^2 / 2 (kcal/mol),
# which makes the unit sqrt(0.502894 amu A^2 / (kcal/mol)) in the engine's convention = 68.9 fs.
UNIT_PS = 0.0689
N_C, C_COL, H_COL = 6, "#3a3d44", "#d9d8d3"

RUN = PROJECTS / "benzene_simulation/md_sim/runs/corrected"
FRAME_PS = 70 * 0.001                # n_save * dt (1 fs)
EQUIL = 300                          # n_equil / n_save: frames before sampling starts


# --------------------------------------------------------------------------- diagram
def ring(ax, cx, cy, rot=0.0, charges=False, scale=1.0):
    ang = np.radians(np.arange(6) * 60 + rot)
    c = np.stack([cx + 1.40 * scale * np.cos(ang), cy + 1.40 * scale * np.sin(ang)], 1)
    h = np.stack([cx + 2.49 * scale * np.cos(ang), cy + 2.49 * scale * np.sin(ang)], 1)
    for i in range(6):
        for a, b in ((c[i], c[(i + 1) % 6]), (c[i], h[i])):
            ax.plot(*zip(a, b), color="#8f8e89", lw=2.2, zorder=1, solid_capstyle="round")
    for p in c:
        ax.add_patch(Circle(p, 0.42 * scale, fc=C_COL, ec="white", lw=0.8, zorder=3))
    for p in h:
        ax.add_patch(Circle(p, 0.28 * scale, fc=H_COL, ec="#8f8e89", lw=0.8, zorder=3))
    if charges:
        ax.text(cx, cy, "δ−", ha="center", va="center", fontsize=8, color=MUTED)
        ax.text(*(h[4] + [0.35, -0.25]), "δ+", ha="left", va="center", fontsize=7.5, color=MUTED)
    return c, h


def engine():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), gridspec_kw={"width_ratios": [1, 1.35, 1.05], "wspace": 0.08})
    for ax in axes:
        ax.set_aspect("equal"); ax.axis("off")

    ax = axes[0]
    ax.set_title("Inside a molecule")
    c, _ = ring(ax, 0, 0, rot=0)
    ax.annotate("", c[1] * 1.04, c[2] * 1.04, arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.6,
                                                              shrinkA=2, shrinkB=2), zorder=5)
    ax.text(0, 2.05, "bond stretch\nk (r − r₀)²", ha="center", va="bottom", fontsize=7.8, color=ORANGE)
    ax.add_patch(Arc(c[4], 1.5, 1.5, theta1=0, theta2=120, color=BLUE, lw=1.8, zorder=5))
    ax.text(0, -2.55, "angle bend\nk (θ − θ₀)²", ha="center", va="top", fontsize=7.8, color=BLUE)
    ax.text(0, -4.0, "torsions keep the ring and H atoms planar\nV₂/2 (1 − cos 2φ)", ha="center", va="top",
            fontsize=7.4, color=MUTED)
    ax.set_xlim(-3.4, 3.4); ax.set_ylim(-5.1, 3.7)

    ax = axes[1]
    ax.set_title("Between atoms")
    _, h1 = ring(ax, -3.4, 0.5, rot=0, charges=True)
    c2, _ = ring(ax, 3.4, -0.5, rot=30, charges=True)
    for a, b in ((h1[0], c2[2]), (h1[0], c2[3]), (h1[1], c2[2]), (h1[5], c2[3])):
        ax.plot(*zip(a, b), color=BLUE, lw=0.9, ls=(0, (2, 2)), zorder=2)
    ax.text(0, 3.0, "Lennard-Jones + Coulomb\n(Ewald sum, periodic box)", ha="center", va="bottom",
            fontsize=7.8, color=BLUE)
    ax.text(0, -3.6, "charges: C −0.115 e, H +0.115 e\nskipped for bonded and angle neighbours, halved three bonds apart",
            ha="center", va="top", fontsize=7.4, color=MUTED)
    ax.set_xlim(-6.2, 6.2); ax.set_ylim(-5.1, 4.9)

    ax = axes[2]
    ax.set_aspect("auto")
    ax.set_title("One time step (BAOAB)")
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    steps = [("B", "half velocity kick from forces"), ("A", "half position drift"),
             ("O", "friction + thermal noise"), ("A", "half position drift"),
             ("F", "wrap into box, recompute forces"), ("B", "half velocity kick")]
    for i, (key, text) in enumerate(steps):
        y = 8.6 - i * 1.55
        color = ORANGE if key == "F" else BLUE if key == "O" else INK
        ax.add_patch(FancyBboxPatch((0.3, y - 0.5), 8.7, 1.05, boxstyle="round,pad=0,rounding_size=0.2",
                                    fc="white", ec="#c9c8c2", lw=0.9))
        ax.text(1.05, y + 0.02, key, ha="center", va="center", fontsize=9.5, weight="bold", color=color)
        ax.text(1.95, y + 0.02, text, va="center", fontsize=7.8)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((1.05, y - 0.52), (1.05, y - 1.0), arrowstyle="-|>",
                                         mutation_scale=7, color=MUTED, lw=0.8, shrinkA=0, shrinkB=0))
    ax.add_patch(FancyArrowPatch((9.1, 0.85), (9.1, 8.6), connectionstyle="arc3,rad=0.22", arrowstyle="-|>",
                                 mutation_scale=9, color=MUTED, lw=0.9, clip_on=False))
    save(fig, "md_engine.svg")


# --------------------------------------------------------------------------- melting
def load_trajectory():
    lines = (RUN / "trajectory.xyz").read_text().split("\n")
    n = int(lines[0])
    frames = len(lines) // (n + 2)
    elements = [lines[2 + i].split()[0] for i in range(12)]
    X = np.array([[[float(v) for v in lines[f * (n + 2) + 2 + i].split()[1:4]] for i in range(n)]
                  for f in range(frames)])
    mols = X.reshape(frames, n // 12, 12, 3)
    mols = mols - BOX * np.round((mols - mols[:, :, :1]) / BOX)          # make molecules whole
    mass = np.array([12.0 if e == "C" else 1.008 for e in elements])
    com = (mols * mass[None, None, :, None]).sum(2) / mass.sum()
    return mols, com


def intermolecular_rdf(mols, frames, edges):
    """C-C, C-H and H-H g(r) counting only atoms in different molecules."""
    carbons, hydrogens = mols[:, :, :N_C], mols[:, :, N_C:]
    n_mol = mols.shape[1]
    n = n_mol * N_C                                                  # atoms of each element
    other = (np.arange(n)[:, None] // N_C) != (np.arange(n)[None] // N_C)
    counts = np.zeros((3, len(edges) - 1))
    for f in frames:
        c, h = (x[f].reshape(n, 3).astype(np.float32) for x in (carbons, hydrogens))
        for k, (a, b) in enumerate(((c, c), (c, h), (h, h))):
            d = a[:, None] - b[None]
            d -= BOX * np.round(d / BOX)
            counts[k] += np.histogram(np.linalg.norm(d, axis=-1)[other], bins=edges)[0]
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    return counts / (len(frames) * n * (n - N_C) * shell / BOX ** 3)


def rdf():
    """All atom pairs (the engine's rdf.dat) beside pairs from different molecules only."""
    mols, _ = load_trajectory()
    all_pairs = np.loadtxt(RUN / "rdf.dat", skiprows=1)
    edges = np.arange(1.5, 12.01, 0.1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    frames = np.arange(EQUIL + 1, len(mols))[::12]
    between = intermolecular_rdf(mols, frames, edges)
    for name, g in zip(("C-C", "C-H", "H-H"), between):
        print(f"between molecules {name}: first maximum g = {g.max():.2f} at {mid[g.argmax()]:.2f} A")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.5), gridspec_kw={"wspace": 0.22})
    for k, (label, color) in enumerate((("C–C", INK), ("C–H", BLUE), ("H–H", ORANGE))):
        a.plot(all_pairs[:, 0], all_pairs[:, k + 1], color=color, lw=1.3, label=label)
        b.plot(mid, between[k], color=color, lw=1.6, label=label)
    a.set_xlim(0.5, 6)
    a.set_ylim(0, None)
    a.set_title("All pairs: bonds within a ring dominate")
    b.axhline(1, color=MUTED, lw=0.8, ls="--")
    b.set_xlim(1.5, 12)
    b.set_ylim(0, None)
    b.set_title("Different molecules only: liquid structure")
    for ax in (a, b):
        ax.set_xlabel("distance r (Å)")
    a.set_ylabel("g(r)")
    b.legend(loc="lower right", fontsize=8)
    save(fig, "md_rdf.svg")


def structure(carbons, com, frames, edges):
    """Centre-of-mass g(r) and <P2(cos angle between ring normals)> per shell, averaged over frames."""
    n = com.shape[1]
    iu = np.triu_indices(n, 1)
    count = np.zeros(len(edges) - 1)
    p2 = np.zeros(len(edges) - 1)
    for f in frames:
        r = carbons[f] - carbons[f].mean(1, keepdims=True)
        normals = np.linalg.svd(r)[2][:, 2]
        d = com[f][:, None] - com[f][None]
        d -= BOX * np.round(d / BOX)
        dist = np.linalg.norm(d, axis=-1)[iu]
        cos = np.abs(normals @ normals.T)[iu]
        which = np.digitize(dist, edges) - 1
        ok = (which >= 0) & (which < len(count))
        count += np.bincount(which[ok], minlength=len(count))
        p2 += np.bincount(which[ok], weights=1.5 * cos[ok] ** 2 - 0.5, minlength=len(count))
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = count / (len(frames) * n * (n - 1) / 2 * shell / BOX ** 3)
    # shells with fewer than one pair per frame are too noisy to show
    return g, np.where(count >= len(frames), p2 / np.maximum(count, 1), np.nan)


def nematic_order(carbons):
    """Largest eigenvalue of the Q tensor of the ring normals: 1 = all rings parallel."""
    r = carbons - carbons.mean(1, keepdims=True)
    normals = np.linalg.svd(r)[2][:, 2]
    q = 1.5 * normals.T @ normals / len(normals) - 0.5 * np.eye(3)
    return np.linalg.eigvalsh(q)[-1]


def melting():
    mols, com = load_trajectory()
    carbons = mols[:, :, :N_C]
    frames = len(com)
    time = np.arange(frames) * FRAME_PS
    order = np.array([nematic_order(c) for c in carbons])
    edges = np.arange(3.0, 12.01, 0.3)
    mid = 0.5 * (edges[1:] + edges[:-1])
    production = np.arange(EQUIL + 1, frames)
    g0, _ = structure(carbons, com, [0], edges)
    g1, _ = structure(carbons, com, production[::3], edges)

    # ring alignment over the production run, in four blocks to show the scatter
    p_edges = np.array([3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0, 11.0, 12.0])
    p_mid = 0.5 * (p_edges[1:] + p_edges[:-1])
    blocks = np.array([structure(carbons, com, block[::3], p_edges)[1] for block in np.array_split(production, 4)])
    p2 = blocks.mean(0)
    print(f"melting: {frames} frames = {time[-1]:.1f} ps; ring order {order[0]:.2f}, production mean "
          f"{order[production].mean():.2f}; P2 {np.round(p2, 3)} +- {np.round(blocks.std(0), 3)}")

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.5, 3.3), gridspec_kw={"wspace": 0.34})
    a.axvspan(0, EQUIL * FRAME_PS, color="#efeeea", lw=0)
    a.text(EQUIL * FRAME_PS / 2, 0.94, "equilibration", ha="center", fontsize=7.5, color=MUTED)
    a.plot(time, order, color=BLUE, lw=1.6)
    a.set_xlim(0, time[-1]); a.set_ylim(0, 1)
    a.set_title("Rings lose their common axis")
    a.set_xlabel("time (ps)"); a.set_ylabel("orientational order  (1 = all parallel)")

    b.plot(mid, g0, color=ORANGE, lw=1.4, label="first frame (minimised lattice)")
    b.plot(mid, g1, color=BLUE, label="production run")
    b.set_xlim(3, 12); b.set_ylim(0, 4.5)
    b.legend(loc="upper right", fontsize=7.5)
    b.set_title("Lattice peaks disappear")
    b.set_xlabel("distance between ring centres (Å)"); b.set_ylabel("g(r)")

    c.axhline(0, color=MUTED, lw=1)
    c.errorbar(p_mid, p2, yerr=blocks.std(0), color=BLUE, marker="o", ms=4, lw=1.6, capsize=2, elinewidth=1)
    c.set_xlim(3, 12); c.set_ylim(-0.5, 1.0)
    c.text(11.8, 0.93, "1 = parallel\n0 = no preference\n−0.5 = perpendicular", ha="right", va="top",
           fontsize=7.5, color=MUTED)
    c.set_title("Closest rings stack parallel")
    c.set_xlabel("distance between ring centres (Å)"); c.set_ylabel(r"alignment  $\langle P_2(\cos\theta)\rangle$")
    save(fig, "md_melting.svg")


if __name__ == "__main__":
    engine()
    melting()
    rdf()
