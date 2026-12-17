"""Generate Figure 3, the slot-selective Raman response.

Required files in --data-dir:
    raman_write_map_final.npz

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
from matplotlib.colors import Normalize


INPUT_FILES = ("raman_write_map_final.npz",)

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


def save_figure(fig, output_dir, name, size, *, crop=True):
    save_pgf(fig, output_dir, name, size, crop=crop)
    compile_figure(r"\input{" + name + ".pgf}", output_dir, name)


def draw(data_dir, output_dir):
    configure()
    matplotlib.rcParams.update({"mathtext.fontset": "stix", "pdf.fonttype": 42})
    z = np.load(data_dir / "raman_write_map_final.npz", allow_pickle=False)
    t = z["times"]
    D = [z["deltas1"], z["deltas2"]]
    POP = [z["pop1"], z["pop2"]]
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.3), sharey=True)
    norm = Normalize(vmin=0, vmax=max(0.85, float(max(p.max() for p in POP))))
    for j, ax in enumerate(axs):
        d, pop = D[j], POP[j]
        # Rasterize only the dense filled contours in the V2 export.
        ax.set_rasterization_zorder(1)
        m = ax.contourf(
            d, t, pop.T, levels=np.linspace(0, norm.vmax, 25), cmap="RdYlBu_r", norm=norm, zorder=0
        )
        ax.contour(
            d, t, pop.T, levels=[0.2, 0.4, 0.6, 0.8], colors="white", linewidths=0.5, alpha=0.8
        )
        ax.plot(
            z["opt_detuning"][j],
            z["opt_duration"][j],
            marker="*",
            ms=8,
            color="white",
            markeredgecolor="black",
            markeredgewidth=0.5,
            ls="none",
        )
        ax.set(xlim=(d.min(), d.max()), ylim=(0, t.max()))
        ax.set_xticks([-0.10, 0.00], labels=[r"$-0.10$", r"$0.00$"])
        ax.tick_params(labelsize=8)
        ax.set_xlabel(r"$\delta_2/\omega_b$", fontsize=9)
        panel(ax, "ab"[j], color="white")
        ax.text(
            0.5,
            1.03,
            rf"$D_{j+1}$",
            transform=ax.transAxes,
            fontsize=8,
            ha="center",
            va="bottom",
            color="#333333",
        )
    axs[0].set_ylabel(r"$\omega_b\,t$", fontsize=9)
    axs[1].tick_params(axis="y", which="both", left=False, labelleft=False)
    fig.subplots_adjust(left=0.17, right=0.83, top=0.86, bottom=0.25, wspace=0.09)
    p0, p1 = axs[0].get_position(), axs[1].get_position()
    cax = fig.add_axes([p1.x1 + 0.02, p0.y0, 0.02, p0.y1 - p0.y0])
    cb = fig.colorbar(m, cax=cax)
    cb.set_ticks([0, 0.4, 0.8])
    cb.ax.tick_params(labelsize=8)
    cb.set_label(r"$P_{D_s}$", fontsize=9)
    save_figure(fig, output_dir, "figM1_raman_response", (3.40, 1.89), crop=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    draw(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
