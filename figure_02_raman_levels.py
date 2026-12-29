"""Generate Figure 2, the Raman energy-level diagram.

Requires Python 3, a TeX installation with pdflatex, and the packages used in the figure preamble.
Run this script with --help for output and input options.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


TEX_PREAMBLE = r"""
\documentclass[border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,xcolor,tikz}
\usetikzlibrary{arrows.meta,decorations.pathmorphing}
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


RAMAN_DIAGRAM = r"""
\providecommand{\ket}[1]{\lvert #1\rangle}
\definecolor{schemegold}{RGB}{169,111,28}
\definecolor{schemered}{RGB}{186,42,38}
\definecolor{schemeblue}{RGB}{35,96,170}
\definecolor{schemegreen}{RGB}{38,126,78}
\begin{tikzpicture}[x=1cm,y=1cm,>=Latex,
	level/.style={line width=0.9pt,line cap=round},
	coupling/.style={{Latex[length=2mm]}-{Latex[length=2mm]},line width=0.8pt},
	gap/.style={{Latex[length=1.4mm]}-{Latex[length=1.4mm]},line width=0.5pt}]
	\draw[level] (0.15,0.55)--(1.15,0.55);
	\node[below,font=\small] at (0.65,0.55) {$\ket{G,1}$};
	\draw[decorate,decoration={snake,amplitude=1.2pt,segment length=5pt},->,line width=0.6pt] (-0.2,1.35)--(0.45,0.68);
	\node[font=\scriptsize,anchor=south] at (-0.2,1.35) {$\omega_b$};
	\draw[level,schemered] (2.35,2.55)--(3.75,2.55);
	\node[above,schemered,font=\small] at (3.05,2.55) {$\ket{B,1}$};
	\draw[schemegold,dashed,line width=0.6pt] (2.35,2.05)--(3.75,2.05);
	\draw[level,schemeblue] (2.35,1.48)--(3.75,1.48);
	\node[below,schemeblue,font=\small] at (3.05,1.48) {$\ket{D_1,0}$};
	\draw[level,schemegreen] (2.35,0.42)--(3.75,0.42);
	\node[below,schemegreen,font=\small] at (3.05,0.42) {$\ket{D_2,0}$};
	\draw[->,schemegold,line width=0.8pt] (1.15,0.66)--(2.35,2.0);
	\node[schemegold,font=\small,anchor=east,align=right] at (1.75,1.75) {$\Omega_s(t)$\\$\omega_{L,s}$};
	\draw[gap,schemered] (2.2,2.08)--(2.2,2.52); \node[schemered,font=\scriptsize,anchor=east] at (2.2,2.3) {$\Delta_I$};
	\draw[coupling,schemeblue] (2.57,2.43)--(2.57,1.60);
	\node[schemeblue,font=\small,anchor=west] at (2.62,1.85) {$g_1$};
	\draw[coupling,schemegreen] (3.60,2.43)--(3.60,0.54);
	\node[schemegreen,font=\small,anchor=west] at (3.65,1.2) {$g_2$};
\end{tikzpicture}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tex-input", action="store_true", help="Write the manuscript TikZ source instead of a PDF."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures"),
        help="Directory for the generated figure (default: figures).",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.tex_input:
        (args.output_dir / "fig2_raman.tex").write_text(RAMAN_DIAGRAM.lstrip(), encoding="utf-8")
    else:
        compile_figure(RAMAN_DIAGRAM, args.output_dir, "figure_02_raman_levels")


if __name__ == "__main__":
    main()
