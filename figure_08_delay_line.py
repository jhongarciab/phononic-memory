"""Generate Figure 8, the fidelity comparison with a matched delay line.

Required files in --data-dir:
    tphi30.jsonl
    tphi30_largo.jsonl

Requires Python 3, NumPy, Matplotlib, and a TeX installation with pdflatex.
Run this script with --help for output and input options.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INPUT_FILES = ("tphi30.jsonl", "tphi30_largo.jsonl")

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


def read_jsonl(data_dir, filename):
    with (data_dir / filename).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def tag(ax, letter, x=-0.16, y=1.02):
    panel(ax, letter, x=max(0, x), y=y, va="bottom")


def draw(data_dir, output_dir):
    """Ventaja de la memoria sobre una linea de retardo, Delta F = F_mem(d) - e^{-alpha v d}, en el plano (alpha, d).
    F_mem propaga r y chi sobre las corridas (r=0, chi=1): F = s e^{-r Gamma_1 d} [1/2 + (F_h-1/2) c_chi].
    """
    from matplotlib.colors import TwoSlopeNorm

    W2, v, G1, t0, T2s = 1.66, 5.11e-3, 1 / 0.67, 3.46, 9.1
    mem = [
        r
        for r in read_jsonl(data_dir, "tphi30.jsonl") + read_jsonl(data_dir, "tphi30_largo.jsonl")
        if r["ok"] and r["f"] == 100.0 and r["Tphi"] == 30.0
    ]

    def model(gB):
        R = sorted([r for r in mem if r["gB"] == gB], key=lambda r: r["T_ns"])
        T = np.array([r["T_ns"] for r in R])
        s = np.array([r["s"] for r in R])
        Fh = np.array([r["Fh"] for r in R])

        def F(Tq, r, chi):
            c = np.exp(-(2 / 3) * (1 - chi) * ((Tq + t0) ** 2 - t0**2) / T2s**2)
            return (
                np.interp(Tq, T, s)
                * np.exp(-r * G1 * (Tq + W2))
                * (0.5 + (np.interp(Tq, T, Fh) - 0.5) * c)
            )

        return F

    al = np.logspace(0, np.log10(300), 300)
    d = np.linspace(W2, 101.66, 300)
    A, Dd = np.meshgrid(al, d)
    cases = (
        (1.0, 0.0, 1.0, r"$\Gamma_B=3\Gamma_1$, perfect darks"),
        (0.2, 0.0, 1.0, r"$\Gamma_B/5$, perfect darks"),
        (0.2, 0.01, 0.93, r"$\Gamma_B/5$, $r=0.01$, $\chi=0.93$"),
    )
    norm = TwoSlopeNorm(0, -0.5, 0.1)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), sharey=True, gridspec_kw={"wspace": 0.08})
    loss_label = r"waveguide loss $\alpha_{\rm dB}$ (dB/mm)"
    for k, (ax, (gB, r, chi, ttl)) in enumerate(zip(axs, cases)):
        fm = model(gB)(d - W2, r, chi)
        FM = np.repeat(fm[:, None], len(al), 1)
        dF = FM - np.maximum(np.exp(-A * v * Dd / (10 / math.log(10))), 0.75)
        pc = ax.pcolormesh(al, d, dF, cmap="RdBu", norm=norm, shading="auto", rasterized=True)
        ax.plot([5.2], [101.66], marker="v", ms=6, color="k", clip_on=False, zorder=6)
        ax.set_xscale("log")
        ax.set_xlim(1, 300)
        ax.set_ylim(W2, 101.66)
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["" if k else "1", "10", "100"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(loss_label)
        ax.set_title(ttl, fontsize=7.8, pad=9)
        tag(ax, "abc"[k], x=-0.1 if k else -0.22)
    axs[0].set_ylabel(r"delay $t_{\rm r}$ (ns)")

    cax = fig.add_axes([0.915, 0.17, 0.012, 0.66])
    cb = fig.colorbar(pc, cax=cax, ticks=[-0.5, -0.4, -0.3, -0.2, -0.1, 0, 0.05, 0.1])
    cb.set_label(r"$F_{\rm memory}-\max(F_{\rm line},\,3/4)$", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    save_figure(fig, output_dir, "figP2_memoria_vs_linea", (7.04, 2.58))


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
    configure()
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    draw(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
