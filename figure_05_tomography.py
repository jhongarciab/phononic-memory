"""Generate Figure 5, the recovered state and the fidelity and phase scans.

Required files in --data-dir:
    tomografia_100GHz.jsonl
    barrido_tphi_100GHz.jsonl

Requires Python 3, NumPy, Matplotlib, and a TeX installation with pdflatex.
The tomography figure also requires SciPy.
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


INPUT_FILES = ("tomografia_100GHz.jsonl", "barrido_tphi_100GHz.jsonl")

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
    "g": "#267e4e",
    "k": "#262626",
}


def read_jsonl(data_dir, filename):
    with (data_dir / filename).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def tag(ax, letter, x=-0.16, y=1.02):
    panel(ax, letter, x=max(0, x), y=y, va="bottom")


def draw(data_dir, output_dir):
    rows = {(r["Tphi"], r["gB"]): r for r in read_jsonl(data_dir, "tomografia_100GHz.jsonl")}

    def rho_c(r):
        R = np.array(r["rho4_re"]) + 1j * np.array(r["rho4_im"])
        R = R / np.trace(R).real
        ph = np.angle(R[0, 3])
        U = np.diag(
            [1, 1, np.exp(-1j * ph), np.exp(-1j * ph)]
        )  # rotacion local de fase (como en F)
        return U.conj().T @ R @ U

    ideal = np.zeros((4, 4))
    ideal[np.ix_([0, 3], [0, 3])] = 0.5
    sel = [
        ((1.3, 1.0), r"$T_\varphi=1.3$ ns"),
        ((30.0, 1.0), r"$T_\varphi=30$ ns"),
        ((30.0, 0.2), r"$T_\varphi=30$ ns, $\Gamma_B/5$"),
    ]
    fig = plt.figure(figsize=(7.2, 5.4))
    labs = [r"$0e$", r"$0\ell$", r"$1e$", r"$1\ell$"]
    for k, (key, name) in enumerate(sel):
        ax = fig.add_subplot(2, 3, k + 1, projection="3d")
        M = rho_c(rows[key]).real
        xx, yy = np.meshgrid(np.arange(4), np.arange(4))
        xx, yy = xx.ravel(), yy.ravel()
        z = M[yy, xx]
        cols = [
            C["d1"] if (i == j and i in (0, 3)) else (C["g"] if {i, j} == {0, 3} else "#bbbbbb")
            for i, j in zip(yy, xx)
        ]
        ax.bar3d(
            xx - 0.3,
            yy - 0.3,
            np.zeros_like(z),
            0.6,
            0.6,
            z,
            color=cols,
            alpha=0.9,
            shade=True,
            edgecolor="k",
            linewidth=0.2,
        )
        for i, j in ((0, 0), (3, 3), (0, 3), (3, 0)):
            x0, y0, h = j - 0.3, i - 0.3, 0.5
            for (a1, b1), (a2, b2) in (
                ((x0, y0), (x0 + 0.6, y0)),
                ((x0 + 0.6, y0), (x0 + 0.6, y0 + 0.6)),
                ((x0 + 0.6, y0 + 0.6), (x0, y0 + 0.6)),
                ((x0, y0 + 0.6), (x0, y0)),
            ):
                ax.plot([a1, a2], [b1, b2], [h, h], color="k", lw=0.6, ls="--")
        ax.set_zlim(0, 0.55)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(labs, fontsize=6.5)
        ax.set_yticklabels(labs, fontsize=6.5)
        ax.set_zticks([0, 0.25, 0.5])
        ax.tick_params(axis="z", labelsize=6.5)
        ax.tick_params(axis="z", pad=-2)
        ax.view_init(elev=28, azim=-55)
        r = rows[key]
        ax.set_title(f"{name}\n$F_h={r['Fh']:.2f}$, $\\eta={r['s']:.2f}$", fontsize=7.5, pad=0)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.98, 0.98, 0.98, 1.0))
        tag(ax, "abc"[k], x=0.02, y=1.16)
    # (d) fidelidad frente a T_phi, con los casos de la tomografia marcados
    from scipy.interpolate import PchipInterpolator

    gsb = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1, 1, 1])[1, :].subgridspec(
        1, 2, width_ratios=[2.3, 1], wspace=0.28
    )
    ax = fig.add_subplot(gsb[0])
    bar = read_jsonl(data_dir, "barrido_tphi_100GHz.jsonl")
    ax.axvspan(8, 50, color="#eeeeee", lw=0, zorder=0)
    ax.text(
        20,
        0.41,
        # Reserve space on the right of the first line to preserve its
        # original position. The reference stays centered on the band.
        "trion $T_\\varphi$\\hspace{15.2657pt}\n(Zhai, $29\\pm21$ ns)",
        fontsize=6.3,
        ha="center",
        va="bottom",
        color="#666666",
    )
    ax.axhline(0.75, color=C["k"], lw=0.7, ls="--")
    ax.text(310, 0.742, "target 3/4", fontsize=6.3, ha="right", va="top")
    for gb, col, name in ((1.0, C["d1"], r"$\Gamma_B=3\Gamma_1$"), (0.2, C["g"], r"$\Gamma_B/5$")):
        R = sorted(
            [r for r in bar if r["gB"] == gb and r["Tphi"] is not None], key=lambda r: r["Tphi"]
        )
        inf = [r for r in bar if r["gB"] == gb and r["Tphi"] is None][0]
        x = np.array([r["Tphi"] for r in R])
        xx = np.logspace(0, np.log10(300), 200)
        for key, ls, lab in (("Fh", "-", r"$F_h$"), ("F", "--", r"$F=\eta F_h$")):
            label = f"{lab}, {name}"
            label = r"$F_h$" if key == "Fh" else r"$F$"
            if gb == 0.2:
                label += f" ({name})"
            y = np.array([r[key] for r in R])
            ax.plot(
                xx,
                PchipInterpolator(np.log(x), y)(np.log(xx)),
                color=col,
                lw=1.5,
                ls=ls,
                label=label,
            )
            ax.plot(x, y, "o", ms=2.6, color=col, mfc=col if key == "Fh" else "white", mew=0.8)
            ax.annotate(
                "",
                xy=(330, inf[key]),
                xytext=(300, inf[key]),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8),
                annotation_clip=False,
            )
    ax.set_xscale("log")
    ax.set_xlim(1, 340)
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel(r"pure dephasing $T_\varphi$ (ns)")
    ax.set_ylabel("fidelity")
    ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1, 0.08), ncol=1, handlelength=1.6)
    tag(ax, "d", x=-0.11, y=1.04)
    # (e) franjas time-bin de los mismos casos
    ax2 = fig.add_subplot(gsb[1])
    phi = np.linspace(0, 2 * np.pi, 300)

    def fringe(M):
        # Project the full retrieved state on +_R. Use the extrema of the
        # same sinusoid we plot, including coherences in the crossed bins.
        plus = np.kron(np.array([[1, 1]]) / np.sqrt(2), np.eye(2))
        Q = plus @ M @ plus.T
        mean = np.trace(Q).real / 2
        signal = mean + np.real(Q[0, 1] * np.exp(1j * phi))
        return signal, abs(Q[0, 1]) / mean

    ax2.plot(phi / np.pi, fringe(ideal)[0], color="k", lw=0.9, ls=":", label="ideal")
    for key, col, lab in (
        ((30.0, 0.2), C["g"], "c"),
        ((30.0, 1.0), C["d1"], "b"),
        ((1.3, 1.0), C["d2"], "a"),
    ):
        signal, V = fringe(rho_c(rows[key]))
        ax2.plot(phi / np.pi, signal, color=col, lw=1.4, label=f"({lab}) $V={V:.2f}$")
    ax2.set_xlim(0, 2)
    ax2.set_ylim(0, 0.55)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["0", r"$\pi$", r"$2\pi$"])
    ax2.set_xlabel(r"phase $\phi$")
    ax2.set_ylabel(r"$P(+_R,\phi)$")
    ax2.legend(fontsize=6.0, loc="upper center", handlelength=1.4, borderaxespad=0.2)
    tag(ax2, "e", x=-0.3, y=1.04)
    save_figure(fig, output_dir, "figP2_tomografia", (6.35, 4.76))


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
