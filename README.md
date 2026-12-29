# Tunable delay of phononic time-bin qubits via Raman access to subradiant excitons

This repository reproduces all eight manuscript figures, including Figure 8
in the appendix. The simulation scripts
integrate the Lindblad dynamics with QuTiP or run the accompanying analytical
and numerical calculations. The plotting scripts render their outputs.
The `data/` directory contains the numerical inputs used in the manuscript
so that all panels can also be regenerated directly from those results.

## Setup

Use Python 3.13 and a TeX distribution with `pdflatex`, PGF/TikZ,
`standalone`, and Latin Modern installed. Install the tested Python packages:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the figures

Render all eight figures from the archived inputs:

```sh
python reproduce.py
```

Recalculate the inputs and then render the figures:

```sh
python reproduce.py --recompute --workers 4
```

Use `--figures` to select figures by manuscript number. For example,
`python reproduce.py --recompute --figures 4 8` runs the captured-packet and
joint-suppression calculations. The figures are written to `build/figures/`.
Recalculated numerical outputs go to `build/data/`. Use `--output-dir` to
run different selections in separate directories. The full recomputation
includes 205 error-budget simulations and 73 optical/acoustic grid entries,
so its runtime depends strongly on the number of workers.

### Use the figures in another LaTeX manuscript

To export the eight figures to the directory containing another `.tex` file:

```sh
python reproduce.py --tex-dir "/path/to/manuscript"
```

The command writes the Figure 1 layout and Figure 2 TikZ source in `figs/`
and the PGF inputs and associated PNG files in `figs/pgf/`. The filenames
match the manuscript's `\input` commands. A LaTeX project based on another
template needs TikZ with `arrows.meta` and `decorations.pathmorphing`,
`graphicx`, and `\graphicspath{{figs/pgf/}}`. For an independent set of
figure sources, use a destination with its own `figs/` directory instead
of a symbolic link to another manuscript's figures. Use `--pgf-dir` when
only the PGF and PNG assets are needed.

| Figure | Calculation |
| --- | --- |
| 1 | `cavidad_tmm.py` computes the acoustic mode with a transfer matrix. The figure script diagonalizes the one-exciton Hamiltonian for the Stark spectrum and draws the pillar schematic. |
| 2 | The figure script typesets the Raman level diagram in TikZ. |
| 3 | `traza_100GHz_tphi30.py` finds the drive peaks used by `parte1_pila.py` in the QuTiP detuning sweeps. |
| 4 | `traza_100GHz_tphi30.py` and `b3_F_tr.py` compute the pulse traces and end-to-end-delay curves. |
| 5 | `tomografia_100GHz.py` and `barrido_tphi_100GHz.py` compute the recovered states and the dephasing dependence. The figure script evaluates the phase fringes from the recovered states. |
| 6 | `coop_validacion.py` performs the error-budget sweep, `coop_analisis_fisico.py` fits the law, and `tphi30.py` supplies the 100-GHz reference points. |
| 7 | `tphi30.py` and `tphi30_largo.py` compute the storage sweeps. The figure script compares the interpolated channel to the analytical delay line. |
| 8 (Appendix A) | `mapa_conjunto.py` computes the joint suppression maps, and `banda_supresion.py` varies the acoustic spectator channels at fixed carrier suppression. |

The three `validar_*.py` modules contain the open-system integrators.
`matched_channel.py` supplies the three-dot Hamiltonian geometry and
bulk acoustic transition rates. In Linux or macOS, the worker count can be
changed without changing the model parameters or stored reference datasets.

## Reproduce the radiative sideband estimates

Run the continuum quadrature and reconstruct the combined-loss estimates in
Appendix A from the archived protocol sweeps.

```sh
python simulation/banda_lateral_radiativa.py
```

The command writes `build/data/banda_lateral_radiativa.json`. The reference
output is in `data/banda_lateral_radiativa.json`. It contains the continuum
rates in units of the isolated-dot radiative rate, the projections for both
receiver-selected delays, and the recovery probability, conditional fidelity,
unconditional fidelity, and measure-and-prepare bound for each combined-loss
scenario. Use `--data-dir` to use recalculated protocol sweeps and `--output`
to save the result elsewhere. This command uses the quadrature and the stored
sweeps without rerunning the Lindblad simulations.

## Reproduce the sideband simulations

Run the full channel with the radiative sideband acting during the whole
protocol.

```sh
mkdir -p build/data
cd build/data
python ../../simulation/banda_lateral_simulada.py
```

The command writes `banda_lateral_simulada.jsonl` in the current directory.
The reference output is in `data/banda_lateral_simulada.jsonl`. Its eight rows
are two controls without the sideband, two with the sideband at the reference
parameters, and four with larger dots, fivefold optical inhibition, and tenfold
acoustic suppression at pure-dephasing times of 30 and 10 ns. Each group covers
both receiver-selected delays. In the output, `s` is the recovery probability,
`Fh` the conditional fidelity, and `F` the unconditional fidelity. The sideband
rates are read from `data/banda_lateral_radiativa.json`. Set `MEMORY_WORKERS`
to change the number of parallel workers.
