"""Calculate the short-wait reference channels at 100 GHz."""

import json, os, itertools, math

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from concurrent.futures import ProcessPoolExecutor

G1 = 1 / 0.67e-9
DIS = {100.0: dict(ls=0.5, ku=0.02, Q=5000.0), 30.0: dict(ls=0.7, ku=0.03, Q=5e14 / 30e9)}


def job(c):
    import validar_nominal as v

    f = c["f"]
    v.FREQ = f
    w0 = 2 * math.pi * f * 1e9
    d = DIS[f]
    cfg = dict(
        ku=d["ku"],
        Q=d["Q"],
        lscale=d["ls"],
        tau=1.05 * 2 / (d["ku"] + 1 / d["Q"]),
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
    )
    try:
        r = v.run(cfg)
        return c | {k: r[k] for k in ("s", "F", "Fh")} | dict(ok=True)
    except Exception as e:
        return c | dict(ok=False, err=repr(e)[:200])


if __name__ == "__main__":
    cases = [
        dict(f=f, Tphi=tp, gB=gb, T_ns=T)
        for f, tp, gb, T in itertools.product((100.0,), (30.0,), (1.0, 0.2), (0.0, 3.18, 12.7))
    ]
    cases += [
        dict(f=f, Tphi=10.0, gB=gb, T_ns=T)
        for f in (100.0,)
        for gb, Ts in ((1.0, (0.0,)), (0.2, (0.0, 3.18, 12.7)))
        for T in Ts
    ]
    with ProcessPoolExecutor(int(os.environ.get("MEMORY_WORKERS", "2"))) as p, open(
        "tphi30.jsonl", "w"
    ) as fh:
        for r in p.map(job, cases, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("DONE", len(cases), flush=True)
