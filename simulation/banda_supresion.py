"""Vary the two off-mode spectator channels at fixed carrier scattering and optical decay."""

import json, os, math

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
        T=3.18e-9 * w0,
        order="FIFO",
        nc=3,
        ns=2,
        gphi=2 / (30e-9) / w0,
        gamma=1.5 * G1 * c["gB"] / w0,
        rloc=0.0,
        wglobal=True,
        wbw=0.2,
        fmat=fmat(c["se"]).tolist(),
        craman=True,
        craman_scale=c["cs"],
        craman_scale_spect=c["cspect"],
    )
    try:
        r = v.run(cfg)
        return c | {k: r[k] for k in ("s", "F", "Fh", "mineig")} | dict(ok=True)
    except Exception as e:
        return c | dict(ok=False, err=repr(e)[:300])


if __name__ == "__main__":
    cells = [dict(gB=1.0, se=15.0, cs=0.03), dict(gB=0.2, se=1.0, cs=0.1)]
    cases = [p | dict(cspect=x) for p in cells for x in (p["cs"], 0.1, 0.3, 1.0)]
    with ProcessPoolExecutor(int(os.environ.get("MEMORY_WORKERS", "2"))) as p, open(
        "banda_supresion.jsonl", "w"
    ) as fh:
        for r in p.map(job, cases, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("DONE", flush=True)
