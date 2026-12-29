"""Reproduce the main-text and appendix figures of the phononic memory manuscript."""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Calculation:
    script: str
    output: str
    rows: int | None = None
    arguments: tuple[str, ...] = ()


CAVITY = Calculation("cavidad_tmm", "cavidad_tmm.npz")
TRACE = Calculation("traza_100GHz_tphi30", "traza_100GHz_tphi30.jsonl", 2)
RAMAN = Calculation("parte1_pila", "raman_write_map_final.npz")
DELAYS = Calculation("b3_F_tr", "b3_F_tr.jsonl", 16)
TOMOGRAPHY = Calculation("tomografia_100GHz", "tomografia_100GHz.jsonl", 4)
DEPHASING = Calculation("barrido_tphi_100GHz", "barrido_tphi_100GHz.jsonl", 22)
VALIDATION = Calculation("coop_validacion", "coop_validacion.jsonl", 205)
FIT = Calculation("coop_analisis_fisico", "coop_resumen.json", arguments=(VALIDATION.output,))
SHORT_WAITS = Calculation("tphi30", "tphi30.jsonl", 10)
GRID = Calculation("mapa_conjunto", "mapa_conjunto.jsonl", 73)
SPECTATORS = Calculation("banda_supresion", "banda_supresion.jsonl", 8)
LONG_WAITS = Calculation("tphi30_largo", "tphi30_largo.jsonl", 6)

FIGURES = {
    1: ("architecture", (CAVITY,)),
    2: ("raman_levels", ()),
    3: ("raman_map", (TRACE, RAMAN)),
    4: ("capture_and_delay", (TRACE, DELAYS)),
    5: ("tomography", (TOMOGRAPHY, DEPHASING)),
    6: ("error_budget", (VALIDATION, FIT, SHORT_WAITS)),
    7: ("delay_line", (SHORT_WAITS, LONG_WAITS)),
    8: ("joint_suppression", (GRID, SPECTATORS)),
}


def recompute(calculations, directory, environment):
    for step in calculations:
        print(f"Calculating {step.output}", flush=True)
        log = directory / f"{step.script}.log"
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.run(
                [sys.executable, str(ROOT / "simulation" / f"{step.script}.py"), *step.arguments],
                cwd=directory,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if process.returncode:
            tail = "\n".join(log.read_text(encoding="utf-8").splitlines()[-25:])
            raise RuntimeError(f"{step.script} failed:\n{tail}")
        output = directory / step.output
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError(f"{step.script} did not write {step.output}")
        if step.rows is not None:
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            errors = [row for row in rows if row.get("ok") is False]
            if len(rows) != step.rows or errors:
                raise RuntimeError(
                    f"{step.output}: {len(rows)} rows of {step.rows} expected, "
                    f"{len(errors)} failed simulations. First failure: {errors[:1]}"
                )


def draw(figures, data_dir, output_dir, *, tex_inputs=False):
    for number in figures:
        suffix, steps = FIGURES[number]
        script = ROOT / f"figure_{number:02d}_{suffix}.py"
        command = [sys.executable, str(script), "--output-dir", str(output_dir)]
        if tex_inputs and number in (1, 2):
            command.append("--tex-input")
        if steps:
            command += ["--data-dir", str(data_dir)]
        print(f"Rendering Figure {number}", flush=True)
        subprocess.run(command, check=True)


def export_sources(figures, data_dir, *, tex_dir=None, pgf_dir=None):
    """Install selected TeX inputs only after every requested figure has rendered."""
    if tex_dir is not None:
        destination = tex_dir / "figs"
        pgf_dir = destination / "pgf"
        directories = (tex_dir, destination, pgf_dir)
    else:
        # A V2 translation may share the whole figs/ directory via a link.
        destination = pgf_dir
        directories = (pgf_dir.parent, pgf_dir) if pgf_dir.name == "pgf" else (pgf_dir,)
        figures = [n for n in figures if n != 2]  # Figure 2 is pure TikZ.
    for path in directories:
        if path.is_symlink():
            raise ValueError(f"Symbolic link at {path}. Choose a separate directory.")
        if path.exists() and not path.is_dir():
            raise ValueError(f"Expected a directory at {path}.")

    # Stage on the destination filesystem so each replacement is atomic.
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination, prefix=".render-") as temporary:
        stage = Path(temporary)
        draw(figures, data_dir, stage, tex_inputs=True)
        files = {p: pgf_dir / p.name for p in stage.iterdir() if p.suffix in (".pgf", ".png")}
        if tex_dir is not None:
            files.update({p: destination / p.name for p in stage.glob("*.tex")})
        for path in files.values():
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f"Refusing to overwrite link or non-regular file {path}.")
        for source, target in files.items():
            target.parent.mkdir(exist_ok=True)
            source.replace(target)
    print(f"Exported {len(files)} files to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=int, choices=FIGURES, nargs="+", default=list(FIGURES))
    destinations = parser.add_mutually_exclusive_group()
    destinations.add_argument(
        "--output-dir", type=Path, default=ROOT / "build", help="Standalone PDF build directory."
    )
    destinations.add_argument(
        "--tex-dir",
        type=Path,
        metavar="PROJECT",
        help="Install TeX sources under PROJECT/figs/. Linked figure directories are refused.",
    )
    destinations.add_argument(
        "--pgf-dir", type=Path, metavar="DIR", help="Write PGF and PNG files directly in DIR."
    )
    parser.add_argument(
        "--recompute", action="store_true", help="Recalculate the numerical inputs."
    )
    parser.add_argument("--workers", type=int, default=2, help="Parallel simulator workers.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    figures = list(dict.fromkeys(args.figures))
    output = args.output_dir.resolve()

    def render(data_dir):
        if args.tex_dir is None and args.pgf_dir is None:
            draw(figures, data_dir, output / "figures")
        else:
            try:
                export_sources(figures, data_dir, tex_dir=args.tex_dir, pgf_dir=args.pgf_dir)
            except ValueError as exc:
                parser.error(str(exc))

    if not args.recompute:
        render(ROOT / "data")
        return

    steps = tuple(dict.fromkeys(step for number in figures for step in FIGURES[number][1]))
    environment = os.environ | {"MEMORY_WORKERS": str(args.workers)}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix="recompute-") as directory:
        work = Path(directory)
        recompute(steps, work, environment)
        render(work)
        data_dir = output / "data"
        data_dir.mkdir(exist_ok=True)
        for step in steps:
            shutil.move(work / step.output, data_dir / step.output)


if __name__ == "__main__":
    main()
