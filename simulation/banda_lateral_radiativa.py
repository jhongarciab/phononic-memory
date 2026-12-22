"""Calculate the radiative sideband and combined-loss estimates in Appendix A."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre


ROOT = Path(__file__).resolve().parents[1]
HBAR = 1.054571817e-34
KB = 1.380649e-23
EV = 1.602176634e-19
RHO = 5370.0
SOUND_SPEED = 5110.0
OMEGA_B = 2 * math.pi * 100e9
GAMMA_1 = 1 / 0.67e-9
GAMMA_B = 3 * GAMMA_1
GAPS = {"D1": 0.125 * OMEGA_B, "D2": 0.300 * OMEGA_B}
DARK = {"D1": np.array([0, 1, -1]) / math.sqrt(2), "D2": np.array([2, -1, -1]) / math.sqrt(6)}
BRIGHT = np.ones(3) / math.sqrt(3)
DOT_SPACING_NM = 11.3
ACCESS_NS = 0.83
STORAGE_WAIT_NS = 3.18
COS_THETA, ANGLE_WEIGHTS = roots_legendre(64)
NODES, WEIGHTS = roots_legendre(4000)


def frequency_grid():
    unit_nodes = (NODES + 1) / 2
    cutoff = 2 * math.pi * 3e12
    return cutoff * unit_nodes**2, cutoff * unit_nodes * WEIGHTS


def spectral_density(omega, axial_nm, lateral_nm):
    q = omega[:, None] / SOUND_SPEED
    radius_squared = (
        axial_nm**2 * COS_THETA**2 + lateral_nm**2 * (1 - COS_THETA**2)
    ) * 1e-18
    exponent = -q**2 * radius_squared / 4
    phi = EV * (7 * np.exp(exponent) + 3.5 * np.exp(exponent / 1.15**2))
    return phi**2 * omega[:, None] ** 3 / (4 * math.pi**2 * HBAR * RHO * SOUND_SPEED**5)


def sideband(spacing_nm, axial_nm, lateral_nm, temperature=0.0, suppressed_band_ghz=None):
    """Evaluate the single-phonon rate relative to GAMMA_1 for each dark state."""
    omega, weights = frequency_grid()
    if suppressed_band_ghz is not None:
        low, high = np.asarray(suppressed_band_ghz) * 2 * math.pi * 1e9
        weights = np.where((low < omega) & (omega < high), 0.03 * weights, weights)

    density = spectral_density(omega, axial_nm, lateral_nm)
    occupation = np.zeros_like(omega)
    if temperature > 0:
        occupation = 1 / np.expm1(np.minimum(HBAR * omega / (KB * temperature), 700))

    positions = np.array([0.0, spacing_nm, -spacing_nm]) * 1e-9
    qz = omega[:, None] / SOUND_SPEED * COS_THETA
    phases = np.exp(1j * qz[..., None] * positions)
    mean_density = density @ ANGLE_WEIGHTS / 2
    zero_gap_weight = weights * (2 * occupation + 1) / omega**2
    huang_rhys = float(np.dot(zero_gap_weight, mean_density))
    results = {"S_HR": huang_rhys, "ZPL": math.exp(-huang_rhys)}
    for state, amplitudes in DARK.items():
        geometric_factor = np.abs(phases @ (amplitudes * BRIGHT)) ** 2
        weighted_density = (density * geometric_factor) @ ANGLE_WEIGHTS / 2
        gap = GAPS[state]
        linewidth_squared = (GAMMA_B / 2) ** 2
        kernel = (occupation + 1) / ((omega + gap) ** 2 + linewidth_squared)
        kernel += occupation / ((omega - gap) ** 2 + linewidth_squared)
        contributions = weights * weighted_density * kernel
        total = np.sum(contributions)
        cumulative = np.cumsum(contributions)
        results[state] = float(3 * total)
        results[f"{state}_G0"] = float(3 * np.dot(zero_gap_weight, weighted_density))
        results[f"{state}_f50_f90_GHz"] = [
            float(omega[np.searchsorted(cumulative, fraction * total)] / (2 * math.pi * 1e9))
            for fraction in (0.5, 0.9)
        ]
        if total > 0:
            cutoff = 2e-3 * EV / HBAR
            centered_cumulative = cumulative - contributions / 2
            results[f"{state}_fraction_within_2_meV"] = float(
                np.interp(cutoff, omega, centered_cumulative) / total
            )

        all_orders = 0.0
        for i, position_i in enumerate(positions):
            for j, position_j in enumerate(positions):
                decorrelation = 1 - np.cos(qz * (position_i - position_j))
                angular_average = (density * decorrelation) @ ANGLE_WEIGHTS / 2
                exponent = -float(np.dot(zero_gap_weight, angular_average))
                all_orders += amplitudes[i] * amplitudes[j] * math.exp(exponent)
        results[f"{state}_all_orders_G0"] = all_orders
    return results


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def average_rate(rates):
    return (rates["D1"] + rates["D2"]) / 2


def appendix_estimates(data_dir, nominal_rates, flatter_rates):
    delay_cases = []
    for point in read_jsonl(data_dir / "b3_F_tr.jsonl"):
        if point["esc"] != "celda" or point["tr"] not in (2.0, STORAGE_WAIT_NS):
            continue
        end_to_end_ns = round(point["tr"] + 2 * ACCESS_NS, 2)
        survival = math.exp(-average_rate(nominal_rates) * GAMMA_1 * end_to_end_ns * 1e-9)
        delay_cases.append(
            {
                "end_to_end_ns": end_to_end_ns,
                "F_without_sideband": point["F"],
                "F_with_sideband": point["F"] * survival,
                "eta_with_sideband": point["s"] * survival,
                "Fh": point["Fh"],
            }
        )
    if len(delay_cases) != 2:
        raise ValueError("Expected both receiver-selected delays in b3_F_tr.jsonl.")

    dephasing_sweep = {
        (row["gB"], row["Tphi"]): row
        for row in read_jsonl(data_dir / "barrido_tphi_100GHz.jsonl")
        if row["T_ns"] == STORAGE_WAIT_NS
    }
    end_to_end_ns = round(STORAGE_WAIT_NS + 2 * ACCESS_NS, 2)
    combined = []
    for point in read_jsonl(data_dir / "mapa_conjunto.jsonl"):
        if point["T_ns"] != STORAGE_WAIT_NS or point["se"] != 1.0 or point["cs"] not in (0.1, 1.0):
            continue
        optical_factor = point["gB"]
        survival = math.exp(
            -average_rate(flatter_rates) * optical_factor * GAMMA_1 * end_to_end_ns * 1e-9
        )
        reference = dephasing_sweep[optical_factor, 30.0]
        times = (3.0, 10.0) if optical_factor == 0.2 else (10.0,)
        for t_phi in times:
            dephasing = dephasing_sweep[optical_factor, t_phi]
            eta = point["s"] * dephasing["s"] / reference["s"] * survival
            conditional_fidelity = point["Fh"] * dephasing["Fh"] / reference["Fh"]
            combined.append(
                {
                    "end_to_end_ns": end_to_end_ns,
                    "optical_rate_factor": optical_factor,
                    "acoustic_rate_factor": point["cs"],
                    "T_phi_ns": t_phi,
                    "eta": eta,
                    "Fh": conditional_fidelity,
                    "F": eta * conditional_fidelity,
                    "measure_and_prepare_bound": eta / 2,
                }
            )
    if len(combined) != 6:
        raise ValueError("Expected six combined-loss scenarios from the archived sweeps.")

    return {
        "receiver_selected_delays": delay_cases,
        "fivefold_broadband_optical_inhibition": {
            "nominal_dot_average_rate": average_rate(nominal_rates) / 5,
            "flatter_dot_average_rate": average_rate(flatter_rates) / 5,
        },
        "combined_losses": combined,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "build" / "data" / "banda_lateral_radiativa.json"
    )
    args = parser.parse_args()

    omega, _ = frequency_grid()
    q = omega / SOUND_SPEED
    phi = EV * (7 * np.exp(-q**2 * 9e-18 / 4) + 3.5 * np.exp(-q**2 * 9e-18 / 1.15**2 / 4))
    isotropic_density = phi**2 * omega**3 / (4 * math.pi**2 * HBAR * RHO * SOUND_SPEED**5)
    np.testing.assert_allclose(
        spectral_density(omega, 3, 3) @ ANGLE_WEIGHTS / 2, isotropic_density, rtol=1e-10
    )
    assert abs(sideband(1e-6, 3, 3)["D1"]) < 1e-10

    dot_shapes = ((3, 3), (4, 4), (5, 5), (2, 5), (3, 6), (3, 8), (5, 10))
    cases = []
    for axial_nm, lateral_nm in dot_shapes:
        name = "manuscript 3/3" if (axial_nm, lateral_nm) == (3, 3) else f"{axial_nm}/{lateral_nm}"
        for spacing_nm in (8.7, DOT_SPACING_NM):
            for temperature in (0.0, 1.0):
                rates = sideband(spacing_nm, axial_nm, lateral_nm, temperature)
                cases.append(dict(dot=name, d_nm=spacing_nm, T_K=temperature, **rates))

    bands = ((70, 130), (50, 200), (50, 300), (50, 500), (0, 500))
    suppression = []
    for band in bands:
        rates = sideband(DOT_SPACING_NM, 3, 3, suppressed_band_ghz=band)
        suppression.append({"band": band, "D1": rates["D1"], "D2": rates["D2"]})

    designs = {
        case["dot"]: case for case in cases if case["d_nm"] == DOT_SPACING_NM and case["T_K"] == 0
    }
    output = {
        "cases": cases,
        "suppression_c003": suppression,
        "appendix_estimates": appendix_estimates(
            args.data_dir, designs["manuscript 3/3"], designs["3/6"]
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
