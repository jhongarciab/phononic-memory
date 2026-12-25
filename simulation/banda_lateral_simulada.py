"""Simulate the full channel with the radiative sideband of the dark states acting during the whole protocol.

The jumps D_s -> G enter with rate gB * r_s * Gamma_1, where r_s comes from banda_lateral_radiativa.json.
For the flatter dots (electron radii of 3 nm along z and 6 nm in plane) every bulk-phonon rate is rescaled
by the ratio of the anisotropic to the isotropic angular average. The eight cases are two controls, two
with the sideband alone, and four with larger dots, optical inhibition, and acoustic suppression.
"""

import json, math, os, types

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import matched_channel as mc
from mapa_conjunto import G1, fmat

HERE = Path(__file__).resolve().parent
RATES = HERE.parent / "data" / "banda_lateral_radiativa.json"
DOT_NAMES = {"3/3": "manuscript 3/3", "3/6": "3/6"}
SOUND_SPEED = 5110.0
X, WX = np.polynomial.legendre.leggauss(200)
Z = np.array([0.0, 11.2827e-9, -11.2827e-9])
ISOTROPIC_RATE = mc.spectral_rate


def sideband_rates(dot):
    """Return r_s for D1 and D2 at zero temperature and the design spacing."""
    for case in json.loads(RATES.read_text(encoding="utf-8"))["cases"]:
        if (case["dot"], case["d_nm"], case["T_K"]) == (DOT_NAMES[dot], 11.3, 0.0):
            return case["D1"], case["D2"]
    raise ValueError(f"No sideband rates for dot {dot}.")


def angular_average(m, q, axial, lateral):
    """Average Phi(q)^2 |sum_i m_i exp(i q z_i cos)|^2 over phonon directions, in eV^2."""
    r2 = axial**2 * X**2 + lateral**2 * (1 - X**2)
    phi = 7 * np.exp(-(q**2) * r2 / 4) + 3.5 * np.exp(-(q**2) * r2 / 1.15**2 / 4)
    return float(np.sum(WX * phi**2 * abs(np.exp(1j * q * X[:, None] * Z) @ m) ** 2) / 2)


def flatter_dot_rate(va, vb, w, dist, c):
    q = w * 2 * math.pi * c["fb_GHz"] * 1e9 / SOUND_SPEED
    m = np.asarray(va) * np.asarray(vb)
    isotropic = angular_average(m, q, 3e-9, 3e-9)
    base = ISOTROPIC_RATE(va, vb, w, dist, c)
    if isotropic <= 1e-12:
        return base
    return base * angular_average(m, q, 3e-9, 6e-9) / isotropic


def simulator():
    """Load validar_nominal with the sideband jumps added after the cavity-loss operator."""
    source = (HERE / "validar_nominal.py").read_text(encoding="utf-8")
    anchor = '    baths.append(np.sqrt(c["kappa"]) * b)\n'
    if source.count(anchor) != 1:
        raise RuntimeError("Cavity-loss operator not found in validar_nominal.py.")
    jumps = (
        '    for s_, r_ in enumerate(cfg.get("rsb", ())):\n'
        '        baths.append(np.sqrt(r_ * 2 * c["gamma"] / 3) * op(q[0] * q[2 + s_].dag(), 0))\n'
    )
    module = types.ModuleType("validar_sideband")
    exec(compile(source.replace(anchor, anchor + jumps), "validar_sideband", "exec"), module.__dict__)
    return module


def job(c):
    mc.spectral_rate = flatter_dot_rate if c["dot"] == "3/6" else ISOTROPIC_RATE
    v = simulator()
    v.FREQ = 100.0
    w0 = 2 * math.pi * 100e9
    cfg = dict(
        ku=0.02,
        Q=5000.0,
        lscale=0.5,
        tau=1.05 * 2 / (0.02 + 1 / 5000),
        w=5.0,
        T=c["T_ns"] * 1e-9 * w0,
        order="FIFO",
        nc=3,
        ns=2,
        gphi=2 / (c["Tphi"] * 1e-9) / w0,
        gamma=1.5 * G1 * c["gB"] / w0,
        rloc=0.0,
        wglobal=True,
        wbw=0.2,
        fmat=fmat(c["se"]).tolist(),
        rtol=1e-9,
        craman=True,
        craman_scale=c["cs"],
    )
    if c["sb"]:
        cfg["rsb"] = sideband_rates(c["dot"])
    r = v.run(cfg)
    keys = ("s", "F", "Fh", "a", "b", "mineig", "trace", "multiphonon", "stored", "seconds")
    return c | {k: r[k] for k in keys} | dict(top=max(x["top_mode"] for x in r["stages"]))


def check_quadrature():
    """The isotropic average must reproduce the closed-form interference factor."""
    distance = abs(Z[:, None] - Z[None, :])
    for w in (0.825, 1.0, 1.175):
        q = w * 2 * math.pi * 1e11 / SOUND_SPEED
        phi = 7 * math.exp(-((q * 3e-9) ** 2) / 4) + 3.5 * math.exp(-((q * 3e-9 / 1.15) ** 2) / 4)
        for s in (1, 2):
            m = mc.V[:, 0] * mc.V[:, s]
            exact = phi**2 * (m @ np.sinc(q * distance / np.pi) @ m)
            np.testing.assert_allclose(angular_average(m, q, 3e-9, 3e-9), exact, rtol=1e-9)


if __name__ == "__main__":
    check_quadrature()
    reference = dict(gB=1.0, se=15.0, cs=0.03, dot="3/3", Tphi=30.0)
    mitigated = dict(gB=0.2, se=1.0, cs=0.1, dot="3/6", sb=True)
    cases = [reference | dict(sb=sb, T_ns=t) for sb in (False, True) for t in (2.0, 3.18)]
    cases += [mitigated | dict(Tphi=tp, T_ns=t) for tp in (30.0, 10.0) for t in (2.0, 3.18)]
    workers = int(os.environ.get("MEMORY_WORKERS", 4))
    with (
        ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool,
        open("banda_lateral_simulada.jsonl", "w", encoding="utf-8") as stream,
    ):
        for row in pool.map(job, cases):
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(row["dot"], row["Tphi"], row["T_ns"], round(row["s"], 4), round(row["F"], 4), flush=True)
