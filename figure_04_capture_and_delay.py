"""Generate Figure 4, the capture trace and the two selected delays.

Required files in --data-dir:
    traza_100GHz_tphi30.jsonl
    b3_F_tr.jsonl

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
from matplotlib.lines import Line2D

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INPUT_FILES = ("traza_100GHz_tphi30.jsonl", "b3_F_tr.jsonl")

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


C = {
    "d1": "#2360aa",
    "b": "#a96f1c",
    "mode": "#555555",
    "g": "#267e4e",
    "k": "#262626",
    "grey": "#737373",
}

NS100 = 1 / (2 * math.pi * 100)  # Nanoseconds per inverse angular-frequency unit at 100 GHz.


def read_jsonl(data_dir, filename):
    with (data_dir / filename).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def tag(ax, letter, x=-0.16, y=1.02):
    panel(ax, letter, x=max(0, x), y=y, va="bottom")


def plot_programmable_delay(ax, access_time, data_dir):
    target = 0.75
    runs = read_jsonl(data_dir, "b3_F_tr.jsonl")
    ax.axhline(target, color=C["grey"], lw=0.7, ls="--", zorder=1)
    cases = (
        ("ideal", "Idealized reference", C["k"], "o"),
        ("celda", "Joint suppression", C["b"], "s"),
    )
    for scenario, label, color, marker in cases:
        samples = sorted(
            (r["tr"], r["F"]) for r in runs if r["ok"] and r["esc"] == scenario and r["tr"] <= 8.0
        )
        waits, fidelities = np.asarray(samples).T
        delays = waits + access_time
        crossing_index = next(
            i for i in range(len(samples) - 1) if fidelities[i] >= target > fidelities[i + 1]
        )
        bracket = slice(crossing_index, crossing_index + 2)
        crossing = np.interp(target, fidelities[bracket][::-1], delays[bracket][::-1])
        selected = (scenario == "celda") & np.isin(waits, (2.0, 3.18))
        ax.plot(
            delays,
            fidelities,
            color=color,
            marker=marker,
            ms=3.8,
            lw=0.85,
            markevery=np.flatnonzero(~selected).tolist(),
            label=label,
        )
        if scenario == "celda":
            ax.plot(
                delays[selected],
                fidelities[selected],
                linestyle="none",
                marker="*",
                ms=7,
                mew=0.7,
                color=color,
                zorder=4,
            )
        ax.plot(crossing, target, marker="x", color=color, ms=5, mew=1.0, zorder=4)
        ax.annotate(
            f"{crossing:.1f} ns",
            (crossing, target),
            xytext=(0, -7),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7,
            color=color,
        )
    ax.set(
        xlim=(1.35, 10.08),
        ylim=(0.71, 0.808),
        xticks=[2, 4, 6, 8, 10],
        yticks=[0.72, 0.75, 0.78, 0.80],
        xlabel=r"end-to-end delay $t_{\rm r}$ (ns)",
        ylabel=r"$F$",
    )
    ax.legend(loc="upper right", fontsize=7, handlelength=1.0, labelspacing=0.25)


def draw(data_dir, output_dir):
    """Plot the capture trace and, for V2, the fidelity of the programmable delay."""
    rows = {r["Tphi"]: r["res"] for r in read_jsonl(data_dir, "traza_100GHz_tphi30.jsonl")}
    tr = rows[30.0]
    W = tr["ctrl"]["W"]
    T = tr["cfg"]["T"]
    xmap = lambda st, t: (st["t0"] + np.asarray(t, float)) * NS100  # tiempo real en ns
    edges = [v * NS100 for v in (0, W, 2 * W, 2 * W + T, 3 * W + T, 4 * W + T)]
    fig, (c, delay_ax) = plt.subplots(1, 2, gridspec_kw={"width_ratios": [1.92, 1], "wspace": 0.30})
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.86)
    plot_programmable_delay(delay_ax, 2 * W * NS100, data_dir)
    tag(c, "a", y=1.13)
    tag(delay_ax, "b", y=1.13)
    shades = ["#e6eefa", "#cddcf2", "#f2f2f2", "#e5f3e8", "#c9e6cf"]
    for i, e in enumerate(edges[:-1]):
        c.axvspan(e, edges[i + 1], color=shades[i], lw=0, zorder=0)
    for e in edges[1:-1]:
        c.axvline(e, color="#888888", lw=0.5, ls=":", zorder=1)
    stages = ("write 1", "write 2", "storage", "read 1", "read 2")
    for i, n in enumerate(stages):
        c.text(
            (edges[i] + edges[i + 1]) / 2,
            1.02,
            n,
            transform=c.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=7,
        )
    d2_color = C["g"]
    for st in tr["series"]:
        x = xmap(st, st["t"])
        c.plot(x, st["d1"], color=C["d1"], lw=1.5)
        c.plot(x, st["d2"], color=d2_color, lw=1.5, ls="--")
        c.plot(x, 5 * np.array(st["mode"]), color=C["mode"], lw=0.8, ls=":")
    c.set_ylim(-0.03, 1.25)
    c.set_yticks([0, 0.5, 1])
    c.set_ylabel("population")
    c.set_xlim(0, edges[-1])
    c.set_xlabel("time (ns)", fontsize=8)
    handles = [
        Line2D([], [], color=C["d1"], lw=1.5, label=r"$P(D_1|R{=}0)$"),
        Line2D([], [], color=d2_color, lw=1.5, ls="--", label=r"$P(D_2|R{=}1)$"),
        Line2D([], [], color=C["mode"], lw=0.8, ls=":", label=r"$5\,\langle b^\dagger b\rangle$"),
    ]
    c.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.23), handlelength=1.6)
    save_figure(fig, output_dir, "figP2_captura_directa", (7.04, 2.3))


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
