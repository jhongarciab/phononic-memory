"""Generate Figure 8, the appendix's joint optical and acoustic suppression maps.

Required files in --data-dir:
    mapa_conjunto.jsonl
    banda_supresion.jsonl

Requires Python 3, NumPy, Matplotlib, and a TeX installation with pdflatex.
Run this script with --help for output and input options.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


INPUT_FILES = ("mapa_conjunto.jsonl", "banda_supresion.jsonl")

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


def draw(data_dir, output_dir):
    configure()
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    R = [
        row
        for row in read_jsonl(data_dir, "mapa_conjunto.jsonl")
        if row["ok"] and not row.get("control")
    ]
    SE = [1.0, 3.0, 7.0, 15.0, 30.0, None]
    CS = [1.0, 0.3, 0.1, 0.03, 0.01, 0.0]
    OPERATING_POINTS = {1.0: (15.0, 0.03), 0.2: (1.0, 0.1)}
    sel = lambda g, se, cs: next(r for r in R if r["gB"] == g and r["se"] == se and r["cs"] == cs)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.08})
    cmap = plt.get_cmap("RdYlBu_r")
    norm = matplotlib.colors.Normalize(0.5, 0.82)
    for ax, g, ttl, lab in (
        (axs[0], 1.0, r"$\Gamma_B=3\Gamma_1$", "a"),
        (axs[1], 0.2, r"modeled radiative rates divided by five", "b"),
    ):
        Z = np.array([[sel(g, se, cs)["F"] for cs in CS] for se in SE])
        im = ax.imshow(Z, cmap=cmap, norm=norm, origin="lower", aspect="auto")
        for i in range(len(SE)):
            for j in range(len(CS)):
                ok = Z[i, j] >= 0.75
                value = norm(Z[i, j])
                lightness = np.dot(cmap(value)[:3], [0.2126, 0.7152, 0.0722])
                dark_text = lightness > 0.54
                ax.text(
                    j,
                    i,
                    f"{Z[i, j]:.3f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    fontweight="bold" if ok else "normal",
                    color="k" if dark_text else "w",
                )
        op_se, op_cs = OPERATING_POINTS[g]
        j, i = CS.index(op_cs), SE.index(op_se)
        outline = (j - 0.455, i - 0.455)
        for color, width in (("#262626", 1.6), ("white", 0.65)):
            ax.add_patch(
                Rectangle(
                    outline, 0.91, 0.91, fill=False, edgecolor=color, linewidth=width, zorder=4
                )
            )
        ax.set_xticks(range(len(CS)))
        ax.set_xticklabels(["1", "0.3", "0.1", "0.03", "0.01", "0"])
        ax.set_xlabel("off-mode acoustic DOS / bulk GaAs")
        ax.set_title(ttl, fontsize=8.5)
        panel(ax, lab, x=0, y=1.02, va="bottom")
    r = [sel(1.0, se, 1.0)["r_D1"] for se in SE]
    axs[0].set_yticks(range(len(SE)))
    axs[0].set_yticklabels(
        [
            (r"$\infty$" if se is None else f"{se:g}") + f"\n$r_{{D_1}}$={x:.3f}"
            for se, x in zip(SE, r)
        ],
        fontsize=6.6,
    )
    axs[0].set_ylabel(r"suppression of finite-size emission of $D_1$")
    cb = fig.colorbar(im, ax=axs, fraction=0.035, pad=0.02)
    cb.set_label(r"$F$ after $3.18$ ns (bold: $F\geq3/4$)")
    controls = read_jsonl(data_dir, "banda_supresion.jsonl")
    carrier_only = {
        (row["gB"], row["se"], row["cs"]): row["F"]
        for row in controls
        if row["ok"] and row["cspect"] == 1.0
    }
    left = carrier_only[(1.0, *OPERATING_POINTS[1.0])]
    right = carrier_only[(0.2, *OPERATING_POINTS[0.2])]
    fig.text(
        0.48,
        -0.059,
        rf"Off-mode suppression at carrier only (bulk spectators):  (a) $F={left:.3f}$,   (b) $F={right:.3f}$",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    save_figure(fig, output_dir, "figP2_mapa_conjunto", (7.04, 2.99))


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
