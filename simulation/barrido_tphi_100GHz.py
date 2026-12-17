"""Sweep pure dephasing in the 100-GHz protocol at a 3.18-ns storage wait."""

import json, os, math

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from concurrent.futures import ProcessPoolExecutor

G1 = 1 / 0.67e-9


def job(c):
    import validar_nominal as v

    f = 100.0
    v.FREQ = f
    w0 = 2 * math.pi * f * 1e9
    ku, Q = 0.02, 5000.0
    cfg = dict(
        ku=ku,
        Q=Q,
        lscale=0.5,
        tau=1.05 * 2 / (ku + 1 / Q),
        w=5.0,
        T=c["T_ns"] * 1e-9 * w0,
        order="FIFO",
        nc=3,
        ns=2,
        gphi=(0.0 if c["Tphi"] is None else 2 / (c["Tphi"] * 1e-9) / w0),
        gamma=1.5 * G1 * c["gB"] / w0,
        rloc=0.0,
        wglobal=True,
        wbw=0.2,
    )
    r = v.run(cfg)
    return c | {k: r[k] for k in ("F", "s", "Fh", "vis")}


if __name__ == "__main__":
    cases = [
        dict(Tphi=tp, gB=gb, T_ns=3.18)
        for gb in (1.0, 0.2)
        for tp in (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 300.0, None)
    ]
    with ProcessPoolExecutor(int(os.environ.get("MEMORY_WORKERS", "2"))) as p, open(
        "barrido_tphi_100GHz.jsonl", "w"
    ) as fh:
        for r in p.map(job, cases):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("DONE", len(cases), flush=True)
