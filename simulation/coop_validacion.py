"""Generate the training and validation sweeps for the zero-wait error budget."""

import json, os, math, itertools, random

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from concurrent.futures import ProcessPoolExecutor

G0 = 0.0572
XS = (0.12, 0.2, 0.3, 0.42, 0.55)


def job(c):
    import validar_nominal_r1 as v

    try:
        v.FREQ = 100.0
        g = G0 * c["ls"]
        ku = c["x"] * g / 0.5
        kint = c["kint"]
        cfg = dict(
            ku=ku,
            Q=1.0 / kint,
            lscale=c["ls"],
            tau=1.05 * 2 / (ku + kint),
            w=5.0,
            T=0.0,
            order="FIFO",
            nc=3,
            ns=2,
            gphi=c["gphi"],
            gamma=c["GB"] / 2,
            cont_scale=c.get("cont", 1.0),
            wglobal=True,
            wbw=0.2,
        )
        if c.get("local"):
            cfg["gphi"] = 0.0
            cfg["gloc_diag"] = c["gphi"]
        r = v.run(cfg)
        return (
            c
            | {k: r[k] for k in ("s", "F", "Fh", "seconds", "omega_max", "multiphonon")}
            | dict(ok=True, ku=ku)
        )
    except Exception as e:
        return c | dict(ok=False, err=repr(e)[:300])


if __name__ == "__main__":
    base = dict(ls=0.5, GB=4e-4, gphi=4e-4, kint=2e-4)
    g = G0 * 0.5
    pts = []

    def add(tag, **kw):
        pts.append(dict(base, **kw) | dict(tag=tag))

    for r in (0.003, 0.05, 0.15, 0.5, 1.5):
        add("GB", GB=r * g)  # Gamma_B/g (base: 0.014)
    for r in (0.15, 0.5):
        add("GB_sin_ruido", GB=r * g, gphi=0.0)
    for gT in (10, 30, 100, 300, 1000):
        add("Tphi", gphi=2 * g / gT)  # g T_phi (base: 143)
    add("Tphi", gphi=0.0)
    for gT in (30, 300):
        add("Tphi_GBalto", gphi=2 * g / gT, GB=0.15 * g)
    for gk in (10, 30, 100, 300, 1000):
        add("kint", kint=g / gk)  # g/kappa_int (base: 143)
    for gk in (10, 30):
        add("kint_sin_ruido", kint=g / gk, gphi=0.0)
    for ls in (0.25, 1.0):
        add("g_abs", ls=ls)  # g a tasas absolutas fijas
    for ls in (0.25, 1.0):
        add(
            "g_escala",
            ls=ls,
            GB=4e-4 * ls / 0.5,
            gphi=4e-4 * ls / 0.5,
            kint=2e-4 * ls / 0.5,
            cont=ls / 0.5,
        )  # todo escalado (cocientes fijos)
    add("base")
    for gT in (30, 300):
        add("local_puro", gphi=2 * g / gT, local=True)
    random.seed(20261113)
    for i in range(12):  # hold-out: combinaciones log-uniformes
        ls = random.choice((0.35, 0.5, 0.7))
        gg = G0 * ls
        add(
            "holdout",
            ls=ls,
            GB=gg * 10 ** random.uniform(-2.3, 0.2),
            gphi=2 * gg / 10 ** random.uniform(1.0, 3.0),
            kint=gg / 10 ** random.uniform(1.0, 3.0),
        )
    cases = [dict(p, x=x, pid=i) for i, p in enumerate(pts) for x in XS]
    cases.sort(key=lambda c: c["x"] * c["ls"])  # las mas largas primero
    print("puntos", len(pts), "corridas", len(cases), flush=True)
    with ProcessPoolExecutor(int(os.environ.get("MEMORY_WORKERS", "2"))) as p, open(
        "coop_validacion.jsonl", "w"
    ) as fh:
        for r in p.map(job, cases, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    print("DONE", len(cases), flush=True)
