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


def draw(figures, data_dir, output_dir):
    for number in figures:
        suffix, steps = FIGURES[number]
        script = ROOT / f"figure_{number:02d}_{suffix}.py"
        command = [sys.executable, str(script), "--output-dir", str(output_dir)]
        if steps:
            command += ["--data-dir", str(data_dir)]
        print(f"Rendering Figure {number}", flush=True)
        subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=int, choices=FIGURES, nargs="+", default=list(FIGURES))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "build")
    parser.add_argument(
        "--recompute", action="store_true", help="Recalculate the numerical inputs."
    )
    parser.add_argument("--workers", type=int, default=2, help="Parallel simulator workers.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    figures = list(dict.fromkeys(args.figures))
    output = args.output_dir.resolve()
    if not args.recompute:
        draw(figures, ROOT / "data", output / "figures")
        return

    steps = tuple(dict.fromkeys(step for number in figures for step in FIGURES[number][1]))
    environment = os.environ | {"MEMORY_WORKERS": str(args.workers)}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix="recompute-") as directory:
        work = Path(directory)
        recompute(steps, work, environment)
        draw(figures, work, output / "figures")
        data_dir = output / "data"
        data_dir.mkdir(exist_ok=True)
        for step in steps:
            shutil.move(work / step.output, data_dir / step.output)


if __name__ == "__main__":
    main()
