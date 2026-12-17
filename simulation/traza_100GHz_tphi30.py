"""Record the populations and the optical control through the full five-stage protocol."""

import json, os, math

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from concurrent.futures import ProcessPoolExecutor


def job(Tphi):
    import validar_traza as v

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
        T=3.18e-9 * w0,
        order="FIFO",
        nc=3,
        ns=2,
        gphi=(0.0 if Tphi is None else 2 / (Tphi * 1e-9) / w0),
        gamma=1.5 / 0.67e-9 / w0,
        wglobal=True,
        wbw=0.2,
    )
    return dict(Tphi=Tphi, res=v.run(cfg))


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("MEMORY_WORKERS", "2"))) as p, open(
        "traza_100GHz_tphi30.jsonl", "w"
    ) as fh:
        for r in p.map(job, [30.0, None]):
            fh.write(json.dumps(r) + "\n")
    print("DONE", flush=True)
