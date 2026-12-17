"""Sweep the storage wait for the idealized and joint-suppression delay curves."""

import json, os, math, itertools

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from concurrent.futures import ProcessPoolExecutor
from mapa_conjunto import fmat, G1


def job(c):
    import validar_nominal as v

    v.FREQ = 100.0
    w0 = 2 * math.pi * 100e9
    cfg = dict(
        ku=0.02,
        Q=5000.0,
        lscale=0.5,
        tau=1.05 * 2 / (0.02 + 1 / 5000),
        w=5.0,
        T=c["tr"] * 1e-9 * w0,
        order="FIFO",
        nc=3,
        ns=2,
        gphi=2 / (30e-9) / w0,
        gamma=1.5 * G1 * c["gB"] / w0,
        rloc=0.0,
        wglobal=True,
        wbw=0.2,
        fmat=fmat(c["se"]).tolist(),
        rtol=1e-9,
    )
    if c["cs"] > 0:
        cfg |= dict(craman=True, craman_scale=c["cs"])
    try:
        r = v.run(cfg)
        return c | {k: r[k] for k in ("s", "F", "Fh", "mineig")} | dict(ok=True)
    except Exception as e:
        return c | dict(ok=False, err=repr(e)[:300])


if __name__ == "__main__":
    pts = [dict(esc="ideal", gB=1.0, se=None, cs=0.0), dict(esc="celda", gB=1.0, se=15.0, cs=0.03)]
    trs = [0.0, 1.0, 2.0, 3.18, 5.0, 8.0, 12.7, 20.0]
    cases = [p | dict(tr=t) for p in pts for t in trs]
    with ProcessPoolExecutor(int(os.environ.get("MEMORY_WORKERS", "2"))) as p, open(
        "b3_F_tr.jsonl", "w"
    ) as fh:
        for r in p.map(job, cases, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("DONE", flush=True)
