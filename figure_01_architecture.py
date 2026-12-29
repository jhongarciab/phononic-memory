"""Generate Figure 1, the pillar, strain profile and Stark spectrum.

Required files in --data-dir:
    cavidad_tmm.npz

Requires Python 3, NumPy, Matplotlib, and a TeX installation with pdflatex.
Run this script with --help for output and input options.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon, Rectangle


INPUT_FILES = ("cavidad_tmm.npz",)

TEX_PREAMBLE = r"""
\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,xcolor,graphicx,pgf}
\providecommand{\mathdefault}[1]{#1}
"""


def compile_figure(body, output_dir, name):
    """Typeset one figure in a temporary directory and save the resulting PDF."""
    output_dir = output_dir.resolve()
    with TemporaryDirectory() as temporary:
        build_dir = Path(temporary)
        tex = build_dir / f"{name}.tex"
        tex.write_text(
            TEX_PREAMBLE + r"\begin{document}" + "\n" + body + "\n" + r"\end{document}" + "\n",
            encoding="utf-8",
        )
        command = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={build_dir}",
            str(tex),
        ]
        result = subprocess.run(command, cwd=output_dir, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        shutil.copyfile(build_dir / f"{name}.pdf", output_dir / f"{name}.pdf")


def configure():
    matplotlib.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath,amssymb}",
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#262626",
            "axes.facecolor": "white",
            "axes.grid": False,
            "text.color": "#262626",
            "axes.labelcolor": "#262626",
            "xtick.color": "#262626",
            "ytick.color": "#262626",
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.top": False,
            "ytick.right": False,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.minor.size": 1.4,
            "ytick.minor.size": 1.4,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "lines.linewidth": 0.9,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
        }
    )


def panel(ax, letter, x=0.03, y=0.97, *, color="#262626", ha="left", va="top"):
    text = ax.text2D if ax.name == "3d" else ax.text
    text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=9,
        color=color,
        ha=ha,
        va=va,
    )


def save_pgf(fig, output_dir, name, size, *, crop=True):
    fig.set_size_inches(*size)
    fig.savefig(
        output_dir / f"{name}.pgf",
        format="pgf",
        dpi=220,
        bbox_inches="tight" if crop else None,
        pad_inches=0.025,
    )
    plt.close(fig)


GAAS = "#a9c0d0"
ALAS = "#eaf0f4"
SPACER = "#eac386"
INK = "#253846"
GOLD = "#a96f1c"
WIDTH, HEIGHT = 139, 154
CENTER, RADIUS, DEPTH = 70, 25, 7.5


def shade(color, factor):
    return np.clip(factor * np.array(to_rgb(color)), 0, 1)


def rim(height, start_angle, end_angle, points=24):
    angles = np.deg2rad(np.linspace(start_angle, end_angle, points))
    return np.column_stack((CENTER + RADIUS * np.cos(angles), height + DEPTH * np.sin(angles)))


def draw_layer(ax, bottom, top, color):
    # Remove the front quarter of the cylinder to expose two radial faces.
    for start, end, light in ((-180, -135, 0.85), (-45, 0, 0.96)):
        face = np.vstack((rim(bottom, start, end), rim(top, end, start)))
        ax.add_patch(Polygon(face, facecolor=shade(color, light), edgecolor="none"))
    for angle, light in ((-135, 1.07), (-45, 0.91)):
        edge_bottom = rim(bottom, angle, angle, points=1)[0]
        edge_top = rim(top, angle, angle, points=1)[0]
        face = [(CENTER, bottom), edge_bottom, edge_top, (CENTER, top)]
        ax.add_patch(Polygon(face, facecolor=shade(color, light), edgecolor="none"))


def draw_mirror(ax, bottom, top, pairs, first_layer):
    """Draw alternating acoustic layers in bottom-to-top order."""
    colors = (GAAS, ALAS) if first_layer == "GaAs" else (ALAS, GAAS)
    thickness = (top - bottom) / (2 * pairs)
    for layer in range(2 * pairs):
        base = bottom + layer * thickness
        draw_layer(ax, base, base + thickness, colors[layer % 2])


def draw_arrow(ax, start, end, *, color=INK, width=0.85, head=7, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=head,
            shrinkA=0,
            shrinkB=0,
            color=color,
            linewidth=width,
        )
    )


def draw_pillar(output_dir):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.2,
            "pdf.fonttype": 42,
        }
    )
    configure()
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.set_axis_off()

    substrate_front_top = 42
    pillar_base = 51
    spacer_bottom, spacer_top = 65, 104
    pillar_top = 133
    ax.add_patch(
        Polygon(
            [(20, 42), (119, 42), (130, 53), (31, 53)],
            facecolor=shade(GAAS, 1.12),
            edgecolor=INK,
            lw=0.6,
        )
    )
    ax.add_patch(
        Polygon(
            [(119, 30), (130, 41), (130, 53), (119, 42)],
            facecolor=shade(GAAS, 0.85),
            edgecolor=INK,
            lw=0.6,
        )
    )
    ax.add_patch(
        Rectangle((20, 30), 99, substrate_front_top - 30, facecolor=GAAS, edgecolor=INK, lw=0.6)
    )
    ax.text(70, 36, "GaAs substrate", color=INK, ha="center", va="center")

    draw_mirror(ax, pillar_base, spacer_bottom, pairs=4, first_layer="GaAs")
    draw_layer(ax, spacer_bottom, spacer_top, SPACER)
    draw_mirror(ax, spacer_top, pillar_top, pairs=10, first_layer="AlAs")
    cap = np.vstack(((CENTER, pillar_top), rim(pillar_top, -45, 225, points=90)))
    ax.add_patch(Polygon(cap, facecolor=shade(GAAS, 1.08), edgecolor=INK, lw=0.65, zorder=3))
    for angle, line_width in ((-180, 0.65), (-135, 0.38), (-45, 0.38), (0, 0.65)):
        edge = np.vstack(
            (rim(pillar_base, angle, angle, points=1), rim(pillar_top, angle, angle, points=1))
        )
        ax.plot(edge[:, 0], edge[:, 1], color=INK, lw=line_width)
    ax.vlines(CENTER, pillar_base, pillar_top, color=INK, lw=0.5)

    panel(ax, "a", x=5 / WIDTH, y=151 / HEIGHT)
    ax.text(CENTER, 147, "GaAs/AlAs DBRs", color=INK, ha="center", va="center")
    ax.text(105, 89, "GaAs\nspacer", color=INK, va="center", linespacing=0.95)
    ax.text(113, 126, r"$z$", color=INK, ha="center", va="bottom")
    draw_arrow(ax, (113, 125), (113, 110), width=0.65, head=5.5)

    dot_levels = {2: 97, 1: 84, 3: 71}
    for dot, y in dot_levels.items():
        ax.add_patch(
            Ellipse(
                (CENTER, y),
                15.5,
                8.0,
                facecolor=GOLD,
                edgecolor="#f7e3c0",
                lw=0.45,
                zorder=4,
            )
        )
        ax.text(
            CENTER, y, str(dot), color="white", ha="center", va="center", fontsize=7.6, zorder=5
        )

    lower, upper = dot_levels[3], dot_levels[1]
    ax.hlines([lower, upper], 78, 83, color=INK, linewidth=0.45)
    draw_arrow(ax, (79.5, lower + 0.2), (79.5, upper - 0.2), width=0.45, head=3.3, style="<->")
    ax.text(81.5, (lower + upper) / 2, r"$d$", color=INK, va="center", fontsize=7.7)

    ax.text(4, 89, "Raman", color=GOLD, va="bottom")
    wave = np.linspace(0, 1, 80)
    ax.plot(4 + 34 * wave, 84 + 1.6 * np.sin(6 * np.pi * wave), color=GOLD, lw=1)
    draw_arrow(ax, (38, 84), (CENTER - RADIUS - 0.8, 84), color=GOLD, width=1, head=7)

    ax.plot([95, 102], [58, 58], color=INK, lw=0.55)
    ax.text(105, 58, r"$\kappa_u$", color=INK, va="center")
    draw_arrow(ax, (60, 12), (60, 29), head=6.5)
    draw_arrow(ax, (82, 29), (82, 12), head=6.5)
    ax.text(60, 7.5, r"$b_{\mathrm{in}}$", color=INK, ha="center", va="center")
    ax.text(82, 7.5, r"$b_{\mathrm{out}}$", color=INK, ha="center", va="center")

    save_pgf(fig, output_dir, "figM0_panel_a", (WIDTH / 72, HEIGHT / 72), crop=False)


def draw_panels(data_dir, output_dir):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )
    GOLD = (169 / 255, 111 / 255, 28 / 255)
    configure()

    # ---- Parameters of the design point
    J, D = 0.10, 11.2827  # J/w_b, distancia entre vecinos [nm]
    LAM = np.array([0.2, 0.130264181, -0.101471615]) * 0.5  # lambda_i/w_b, puntos (1, 2, 3)
    WB_UEV = 4.1357e-15 * 100e9 * 1e6  # hbar w_b a 100 GHz [ueV]
    B = np.ones(3) / np.sqrt(3)
    D1 = np.array([0, 1, -1]) / np.sqrt(2)
    D2 = np.array([2, -1, -1]) / np.sqrt(6)
    U = np.array([B, D1, D2])
    Lam = U @ np.diag(LAM) @ U.T
    A3 = np.array([[0.0381, 0.0473, 0.0437], [0.0473, 0.0072, -0.0334], [0.0437, -0.0334, 0.0691]])
    assert np.allclose(Lam, A3, atol=6e-5), Lam

    d = np.load(data_dir / "cavidad_tmm.npz", allow_pickle=False)
    # un archivo por panel; (b) y (c) con el mismo tamano de figura y la misma caja de ejes (la de c), una al lado de la otra;
    # el margen derecho es el espacio de la barra de color de (c)
    FS_CD = (2.95, 2.35)
    ADJ = dict(left=0.20, right=0.76, bottom=0.24, top=0.89)
    figc, axc = plt.subplots(figsize=FS_CD)
    figc.subplots_adjust(**ADJ)
    figd, axd = plt.subplots(figsize=FS_CD)
    figd.subplots_adjust(**ADJ)

    # ---- (b) perfil de deformacion
    z = d["z"] * 1e9
    eps = d["eps"]
    al = d["mats"]
    s0, s1 = float(d["zsp0"]) * 1e9, float(d["zsp1"]) * 1e9
    x = z - 0.5 * (s0 + s1)  # origen en el centro del espaciador
    XW = 80
    win = (x > -XW) & (x < XW)
    edges = np.flatnonzero(np.diff(al.astype(int)) != 0)
    starts = np.r_[0, edges + 1]
    ends = np.r_[edges, len(al) - 1]
    for a, b in zip(starts, ends):
        if al[a]:
            axc.add_patch(Rectangle((x[a], -1.3), x[b] - x[a], 2.75, color="0.86", lw=0, zorder=0))
    axc.axhline(0, color="0.5", lw=0.4, zorder=1)
    # antinodo dentro del espaciador mas cercano al centro; el punto 1 queda a 4 nm de el, el 2 hacia el antinodo
    ins = (x > -0.5 * (s1 - s0)) & (x < 0.5 * (s1 - s0))
    # antinodo de deformacion mas cercano al centro del espaciador (maximo local de |eps|)
    ea = abs(eps)
    pk = np.flatnonzero(ins[1:-1] & (ea[1:-1] > ea[:-2]) & (ea[1:-1] >= ea[2:])) + 1
    ia = pk[np.argmin(abs(x[pk]))]
    xa = x[ia]
    if eps[ia] < 0:
        eps = -eps
    zdot = {
        1: xa + 4.0,
        2: xa + 4.0 - D,
        3: xa + 4.0 + D,
    }  # punto 2 hacia el espejo superior, como en (a)
    axc.plot(x[win], eps[win], color="0.15", lw=0.9, zorder=2)
    eps_at = {k: np.interp(v, x, eps) for k, v in zdot.items()}
    for k, v in zdot.items():
        axc.plot([v], [eps_at[k]], "o", ms=5.2, mfc=GOLD, mec="k", mew=0.5, zorder=4)
        dy = {1: 0.10, 2: 0.05, 3: -0.06}[k]
        dx = 4.1 if k == 1 else -4.1
        axc.annotate(
            str(k),
            (v, eps_at[k] + dy),
            xytext=(dx, 0),
            textcoords="offset points",
            ha="left" if k == 1 else "right",
            va="center",
            fontsize=7.5,
            zorder=5,
        )
    axc.text(0.0, 1.40, "GaAs spacer", ha="center", va="top", fontsize=7.5, color="0.3")
    axc.set_xlim(-XW, XW)
    axc.set_ylim(-1.3, 1.45)
    axc.set_yticks([-1, -0.5, 0, 0.5, 1])
    axc.set_xlabel(r"$z$ (nm)")
    axc.set_ylabel(r"$\varepsilon_{zz}/\varepsilon_{\max}$")
    panel(axc, "b", x=0, y=1.04, va="bottom")

    # ---- (c) espectro de un exciton frente a la sintonia Stark del punto 1 (color: peso brillante)
    eps1 = -2 * J
    eps2 = -9 / 8 * J
    dl = np.linspace(-0.5, 0.5, 2001) * J
    Es, Ws = [], []
    for dd in dl:
        h = np.array([[eps1 + dd, J, J], [J, eps2, J / 8], [J, J / 8, eps2]])
        e, v = np.linalg.eigh(h)
        Es.append(e)
        Ws.append((B @ v) ** 2)
    Es, Ws = np.array(Es), np.array(Ws)
    xd = dl * WB_UEV

    def colorear(ax):
        norm = matplotlib.colors.LogNorm(1e-4, 1)
        cmap = plt.get_cmap("plasma_r")
        for k in range(3):
            points = np.column_stack((xd, Es[:, k]))
            weights = np.clip(Ws[:-1, k], 1e-4, 1)
            colors = cmap(norm(weights))
            starts = np.r_[0, np.flatnonzero(np.any(colors[1:] != colors[:-1], axis=1)) + 1]
            ends = np.r_[starts[1:], len(weights)]
            paths = [points[start : end + 1] for start, end in zip(starts, ends)]
            collection = LineCollection(paths, colors=colors[starts], lw=1.6)
            ax.add_collection(collection)
        ax.axvline(0, color="0.5", lw=0.5, ls=":")
        ax.set_xlim(xd[0], xd[-1])
        ax.set_ylim(-0.36, 0.06)
        ax.set_ylabel(r"$E/\omega_b$")
        # etiquetas de los estados: (x en fraccion de xd[-1], desplazamiento vertical en w_b)
        for k, lab, dy, lift in (
            (2, r"$B$", 0.005, 1.4),
            (1, r"$D_1$", 0.005, 0),
            (0, r"$D_2$", 0.008, 1.4),
        ):
            xl = 0.55 * xd[-1]
            ax.annotate(
                lab,
                (xl, np.interp(xl, xd, Es[:, k]) + dy),
                xytext=(0, lift),
                textcoords="offset points",
                color="k",
                fontsize=7.5,
                ha="left",
                va="bottom",
            )
        # Both gaps refer to zero Stark shift. Offset only the annotations
        # horizontally so that the arrows straddle the dashed guide.
        energies = Es[np.argmin(abs(xd))]
        for side, k, lab in ((1, 1, r"$G_1$"), (-1, 0, r"$G_2$")):
            xa = side * 1.3  # microelectronvolts
            yB, yk = energies[2], energies[k]
            ax.annotate(
                "",
                xy=(xa, yB),
                xytext=(xa, yk),
                arrowprops=dict(arrowstyle="<->", lw=0.5, color="0.3", shrinkA=0, shrinkB=0),
            )
            ax.text(
                xa + side * 0.8, 0.5 * (yB + yk) - (0.012 if k == 0 else 0),
                lab, fontsize=7, va="center", ha="left" if side > 0 else "right",
            )
        cax = ax.inset_axes(
            [1.04, 0.09, 0.045, 0.82]
        )  # barra mas corta: su titulo cabe dentro de la altura del panel
        cb = ax.figure.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.ax.set_title(r"$|\langle B|\psi\rangle|^2$", fontsize=7.5, pad=7, loc="left")
        cb.ax.tick_params(labelsize=7)

    colorear(axd)
    axd.set_xlabel(r"Stark shift $\delta\varepsilon_1$ ($\mu$eV)")
    panel(axd, "c", x=0, y=1.04, va="bottom")

    for f_, n_ in ((figc, "figM0_panel_b"), (figd, "figM0_panel_c")):
        save_pgf(f_, output_dir, n_, (2.48, 1.95), crop=False)


LAYOUT = r"""
\begin{minipage}[c]{0.26\linewidth}\centering\resizebox{\linewidth}{!}{\input{figs/pgf/figM0_panel_a.pgf}}\end{minipage}\hfill
\begin{minipage}[c]{0.355\linewidth}\centering
\makebox[\linewidth][c]{\kern18pt\input{figs/pgf/figM0_panel_b.pgf}\kern-18pt}
\end{minipage}\hfill
\begin{minipage}[c]{0.355\linewidth}\centering\input{figs/pgf/figM0_panel_c.pgf}\end{minipage}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tex-input", action="store_true", help="Write the manuscript TeX layout instead of a PDF."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures"),
        help="Directory for the generated figure (default: figures).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing the input files listed in the module docstring (default: data).",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename in INPUT_FILES:
        if not (args.data_dir / filename).is_file():
            parser.error(f"missing input file: {args.data_dir / filename}")
    with matplotlib.rc_context():
        draw_pillar(args.output_dir)
    with matplotlib.rc_context():
        draw_panels(args.data_dir, args.output_dir)
    if args.tex_input:
        (args.output_dir / "fig1_arquitectura.tex").write_text(LAYOUT.lstrip(), encoding="utf-8")
    else:
        body = r"\begin{minipage}{510pt}" + LAYOUT.replace("figs/pgf/", "") + r"\end{minipage}"
        compile_figure(body, args.output_dir, "figure_01_architecture")


if __name__ == "__main__":
    main()
