"""GATr algebra figures for the portfolio (exact maths, no model or data needed).

    /Applications/anaconda3/envs/chandra/bin/python tools/gatr_figures.py

Writes assets/gatr_product.svg (the geometric product of G(3,0,1)) and
assets/gatr_basis.svg (the nine equivariant linear basis maps).
"""
import itertools
import sys

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from build_figures import BLUE, INK, MUTED, ORANGE, save

# blades in grade order: 1, e0..e3, e01..e23, e012..e123, e0123
BLADES = [c for grade in range(5) for c in itertools.combinations(range(4), grade)]
NAMES = ["1" if not b else "e" + "".join(map(str, b)) for b in BLADES]
GRADE_EDGES = [0.5, 4.5, 10.5, 14.5]


def blade_product(a, b):
    """Geometric product of two basis blades of G(3,0,1): (sign, blade index). e0^2 = 0, ei^2 = 1."""
    seq, sign = list(a) + list(b), 1
    for i in range(len(seq)):                       # sort generators, one sign flip per swap
        for j in range(len(seq) - 1 - i):
            if seq[j] > seq[j + 1]:
                seq[j], seq[j + 1] = seq[j + 1], seq[j]
                sign = -sign
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == seq[i + 1]:
            if seq[i] == 0:
                return 0, 0
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return sign, BLADES.index(tuple(out))


def product_table():
    table = np.zeros((16, 16, 16))
    for i, a in enumerate(BLADES):
        for j, b in enumerate(BLADES):
            sign, k = blade_product(a, b)
            table[i, j, k] += sign
    # associativity over every triple of blades checks the signs
    assert np.allclose(np.einsum("ijm,mkn->ijkn", table, table), np.einsum("jkm,imn->ijkn", table, table))
    return table


def grade_lines(ax):
    for edge in GRADE_EDGES:
        ax.axhline(edge, color=INK, lw=0.5)
        ax.axvline(edge, color=INK, lw=0.5)


def main():
    table = product_table()
    three = ListedColormap([ORANGE, "#f1f0ec", BLUE])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], 3)

    # product e_i e_j: each cell shows the resulting blade, coloured by its sign
    sign = table.sum(axis=2)
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.imshow(sign, cmap=three, norm=norm)
    for i in range(16):
        for j in range(16):
            if sign[i, j]:
                ax.text(j, i, NAMES[int(np.argmax(np.abs(table[i, j])))], ha="center", va="center",
                        fontsize=5.6, color="white")
    ax.set_xticks(range(16), NAMES, rotation=90, fontsize=7)
    ax.set_yticks(range(16), NAMES, fontsize=7)
    ax.xaxis.tick_top()
    ax.grid(False)
    grade_lines(ax)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, "#f1f0ec")]
    ax.legend(handles, ["+1", "−1", "zero (e0² = 0)"], loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    save(fig, "gatr_product.svg")

    # the nine basis maps of an E(3)-equivariant linear layer: <x>_k and e0<x>_k
    grade = np.array([len(b) for b in BLADES])
    e0 = table[NAMES.index("e0")].T                          # matrix of x -> e0 x
    maps = [(f"grade {k}", np.diag((grade == k).astype(float))) for k in range(5)]
    maps += [(f"e0 · grade {k}", e0 @ np.diag((grade == k).astype(float))) for k in range(4)]
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.3))
    for ax, (title, matrix) in zip(axes.flat, maps):
        ax.imshow(matrix, cmap=three, norm=norm)
        grade_lines(ax)
        ax.set_title(title, loc="center", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.05, 0.5, "each panel:\n16 × 16 matrix\ncolumns: input blade\nrows: output blade",
                       fontsize=8.5, color=MUTED, va="center")
    fig.subplots_adjust(wspace=0.12, hspace=0.18)
    save(fig, "gatr_basis.svg")


if __name__ == "__main__":
    main()
