"""Sweep finite-size optical emission and off-mode Raman scattering at a 3.18-ns wait."""

import json, os, math, itertools

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from concurrent.futures import ProcessPoolExecutor

G1 = 1 / 0.67e-9
KOPT = 2 * math.pi * 3.5 / 950.0
D = float(os.environ.get("PILA_D", "11.2827"))
Z = np.array([0.0, D, -D])


def f(x):
    return 1.0 if x == 0 else 1.5 * (math.sin(x) / x + math.cos(x) / x**2 - math.sin(x) / x**3)


F0 = np.array([[f(KOPT * abs(Z[i] - Z[j])) for j in range(3)] for i in range(3)])


def fmat(se):
    return np.ones((3, 3)) if se is None else np.ones((3, 3)) + (F0 - 1.0) / se


def rd1(F):
    v = np.array([0, 1, -1]) / math.sqrt(2)
    return float(v @ F @ v)


def job(c):
    import validar_nominal as v

    v.FREQ = 100.0
    w0 = 2 * math.pi * 100e9
    F = fmat(c["se"])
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
        gphi=2 / (30e-9) / w0,
        gamma=1.5 * G1 * c["gB"] / w0,
        rloc=0.0,
        wglobal=True,
        wbw=0.2,
        fmat=F.tolist(),
    )
    if c["cs"] > 0:
        cfg |= dict(craman=True, craman_scale=c["cs"])
    try:
        r = v.run(cfg)
        return c | {k: r[k] for k in ("s", "F", "Fh")} | dict(ok=True, r_D1=rd1(F), d=D)
    except Exception as e:
        return c | dict(ok=False, err=repr(e)[:300])


if __name__ == "__main__":
    print("d =", D, "r_D1(s_e=1) =", rd1(F0), flush=True)
    SE = (1.0, 3.0, 7.0, 15.0, 30.0, None)
    CS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.0)
    cases = [dict(gB=1.0, T_ns=3.18, se=None, cs=0.0, control=True)]  # debe repetir 0.772
    cases += [
        dict(gB=g, T_ns=3.18, se=se, cs=cs)
        for g in (1.0, 0.2)
        for se, cs in itertools.product(SE, CS)
    ]
    with ProcessPoolExecutor(int(os.environ.get("MEMORY_WORKERS", "2"))) as p, open(
        "mapa_conjunto.jsonl", "w"
    ) as fh:
        for r in p.map(job, cases, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("DONE", flush=True)
