"""Generate Figure 6, the error-budget fit and validation.

Required files in --data-dir:
    coop_resumen.json
    coop_validacion.jsonl
    tphi30.jsonl

Requires Python 3, NumPy, Matplotlib, and a TeX installation with pdflatex.
Run this script with --help for output and input options.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from collections import defaultdict
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INPUT_FILES = ("coop_resumen.json", "coop_validacion.jsonl", "tphi30.jsonl")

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
    "d2": "#ba2a26",
    "b": "#a96f1c",
    "g": "#267e4e",
    "p": "#7b3f98",
}

DI = (1.125, 1.30)  # Intermediate detunings in units of omega_b.
OMX = (0.233, 0.294)  # Peak drive amplitudes in units of omega_b.


def read_jsonl(data_dir, filename):
    with (data_dir / filename).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def tag(ax, letter, x=-0.16, y=1.02):
    panel(ax, letter, x=max(0, x), y=y, va="bottom")


def draw(data_dir, output_dir):
    """(a) Compromiso en x: error simulado (puntos) y ley (lineas) para cuatro puntos del barrido.
    (b) Error predicho por la ley frente al simulado en las 205 corridas de coop_validacion.jsonl.
    """
    co = json.loads((data_dir / "coop_resumen.json").read_text(encoding="utf-8"))["eps<0.5"]["coef"]
    e0, e1, A, B, Cc = (co[k] for k in ("e0", "e1", "A", "B", "C"))
    G0 = 0.0946

    def law(ls, GB, gphi, kint, x):
        g = G0 * ls
        return e0 + e1 * g + A * x * GB / g + (B * gphi / 2 + Cc * kint) / (x * g)

    def xof(r):
        return 0.5 * (r["omega_max"][0] / DI[0] + r["omega_max"][1] / DI[1])

    rows = [
        r
        for r in read_jsonl(data_dir, "coop_validacion.jsonl")
        if r["ok"] and max(r["omega_max"]) <= 0.89
    ]
    P = defaultdict(list)
    for r in rows:
        P[r["pid"]].append(r)
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.3, "width_ratios": [1.05, 1]}
    )
    _g = G0 * 0.5
    _r = {r["pid"]: r for r in rows}
    sel = (
        (6, C["g"], rf"$g/\Gamma_B={_g / _r[6]['GB']:.1f}$, no dephasing"),
        (3, C["d2"], rf"$g/\Gamma_B={_g / _r[3]['GB']:.1f}$"),
        (26, C["d1"], "base point"),
        (9, C["p"], rf"$gT_\varphi={2 * _g / _r[9]['gphi']:.0f}$"),
    )
    for pid, col, lab in sel:
        S = sorted(P[pid], key=xof)
        r = S[0]
        xs = np.array([xof(q) for q in S])
        es = np.array([1 - q["F"] for q in S])
        xx = np.linspace(0.065, 0.5, 200)
        a.plot(xx, law(r["ls"], r["GB"], r["gphi"], r["kint"], xx), color=col, lw=1.3)
        a.plot(xs, es, "o", color=col, ms=4.2, mec="white", mew=0.5, label=lab, zorder=4)
        xst = math.sqrt((B * r["gphi"] / 2 + Cc * r["kint"]) / (A * r["GB"]))
        if xst < 0.5:
            a.plot(
                xst,
                law(r["ls"], r["GB"], r["gphi"], r["kint"], xst),
                marker="v",
                color=col,
                ms=6,
                zorder=5,
            )
    a.axvspan(0.44, 0.55, color="#eeeeee", lw=0, zorder=0)
    a.text(0.47, 0.57, "$x$\ncap", fontsize=6.5, ha="center", va="top", color="#666666")
    # Include the four low-drive samples at x near 0.074.
    a.set_xlim(0.06, 0.5)
    a.set_ylim(0.1, 0.6)
    a.set_xlabel(r"mean peak ratio $x$")
    a.set_ylabel(r"error $\varepsilon=1-F$")
    a.legend(fontsize=7, loc="upper left", handlelength=1.0, ncol=1, columnspacing=0.8)
    tag(a, "a", x=-0.18)
    # (b) paridad
    b.axvspan(0.5, 1, color="#eeeeee", lw=0, zorder=0)
    b.text(
        0.97,
        0.06,
        "outside domain\n($\\varepsilon>0.5$)",
        fontsize=6.3,
        ha="right",
        va="bottom",
        color="#666666",
    )
    b.plot([0, 1], [0, 1], color="k", lw=0.8)
    for tagset, mk, col, lab in (
        (None, "o", C["d1"], "fit"),
        ("holdout", "s", C["b"], "holdout"),
        ("local_puro", "D", C["p"], "local dephasing"),
    ):
        R = [
            r
            for r in rows
            if (r["tag"] == tagset if tagset else r["tag"] not in ("holdout", "local_puro"))
        ]
        es = np.array([1 - r["F"] for r in R])
        el = np.array([law(r["ls"], r["GB"], r["gphi"], r["kint"], xof(r)) for r in R])
        b.plot(
            es,
            el,
            mk,
            ms=3.0,
            mfc="none" if tagset else col,
            mec=col,
            mew=0.7,
            label=lab,
            alpha=0.85,
        )
    w0 = 2 * math.pi * 100e9
    G1 = 1 / 0.67e-9
    x100 = 0.5 * (OMX[0] / DI[0] + OMX[1] / DI[1])
    for r in read_jsonl(data_dir, "tphi30.jsonl"):
        if r["ok"] and r["f"] == 100.0 and r["T_ns"] == 0.0:
            el = law(0.5, 3 * G1 * r["gB"] / w0, 2 / (r["Tphi"] * 1e-9) / w0, 1 / 5000, x100)
            b.plot(1 - r["F"], el, "*", ms=10, mfc=C["d2"], mec="k", mew=0.5, zorder=6)
    b.plot([], [], "*", ms=9, mfc=C["d2"], mec="k", mew=0.5, label="design")
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    b.set_aspect("equal")
    b.set_xlabel(r"simulated $\varepsilon$")
    b.set_ylabel(r"law $\varepsilon$")
    b.legend(fontsize=7, loc="upper left", handlelength=1.0)
    tag(b, "b", x=-0.22)
    save_figure(fig, output_dir, "figP2_ley_validacion", (5.78, 2.56))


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
