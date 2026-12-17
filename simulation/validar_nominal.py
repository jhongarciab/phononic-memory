"""Integrate the write, store and read sequence with the hybrid acoustic port. All frequencies are in units of omega_b."""

import json, sys, time, math, os
import numpy as np
import qutip as qt
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar

import matched_channel as mc
from captura import gdesign

FREQ = 100.0
W0 = 1.0  # unidades de omega_b


def base_config(ku, q=1e3):
    return mc.DEFAULT | dict(
        fb_GHz=FREQ,
        kappa=1.0 / q,
        kin=ku,
        kout=ku,
        G1=0.125,
        G2=0.30,
        geometry="line",
        separation_nm=11.2827,
    )


def calibrate(c, slot, nc=3):
    """Tablas Omega -> (G_eff, delta) del cruce evitado |G,1> <-> |D_s,0>."""
    gap = c["G1"] if slot == 0 else c["G2"]
    se = np.zeros((4, 4))
    se[1:, 1:] = mc.V.T @ np.diag(c["lambdas"]) @ mc.V
    bm = np.diag(np.sqrt(np.arange(1, nc)), 1)
    h = (
        np.kron(np.eye(4), bm.T @ bm)
        + np.kron(np.diag([0, 0, -c["G1"], -c["G2"]]), np.eye(nc))
        + np.kron(se, bm + bm.T)
    )
    nex = np.kron(np.diag([0, 1, 1, 1.0]), np.eye(nc))
    dr = np.zeros((4, 4))
    dr[0, 1] = dr[1, 0] = 1
    dr = np.kron(dr, np.eye(nc))
    i0, i1 = 1, (slot + 2) * nc
    amps = np.linspace(0.01, 0.9, 90)
    gs = []
    ds = []
    for amp in amps:

        def split(delta):
            vals, vecs = eigh(h + (1 + gap + delta) * nex + amp * dr)
            idx = np.argsort(abs(vecs[i0]) ** 2 + abs(vecs[i1]) ** 2)[-2:]
            return abs(vals[idx[1]] - vals[idx[0]])

        guess = -(amp**2) / (1 + gap)
        r = minimize_scalar(
            split, bounds=(guess - 0.12, guess + 0.12), method="bounded", options={"xatol": 1e-12}
        )
        gs.append(r.fun / 2)
        ds.append(r.x)
    A0 = np.r_[0.0, amps]
    G0 = np.r_[0.0, gs]
    D0 = np.r_[0.0, ds]
    assert np.all(np.diff(G0) > 0), "G_eff(Omega) no monotona"
    return dict(
        omega_of_g=lambda g: np.interp(g, G0, A0),
        delta=lambda om: np.interp(om, A0, D0),
        g_over_omega0=float(gs[0] / amps[0]),
        delta0=float(ds[0]),
    )


def run(cfg):
    start = time.time()
    c = base_config(cfg["ku"], cfg.get("Q", 1e3)) | dict(
        lambdas=[x * cfg.get("lscale", 1.0) for x in (0.2, 0.130264181, -0.101471615)],
        nc=cfg.get("nc", 3),
        ns=cfg.get("ns", 2),
        gphi=cfg.get("gphi", 4e-4),
        gamma=cfg.get("gamma", 0.0002),
        rtol=cfg.get("rtol", 2e-9),
    )
    tau = cfg["tau"] * W0
    W = cfg.get("w", 6.0) * tau
    T = cfg["T"] * W0
    kap = c["kappa"] + c["kin"]
    dims = [4, c["nc"], 2, c["ns"], c["ns"], 2]

    def op(a, pos):
        return qt.tensor([a if j == pos else qt.qeye(n) for j, n in enumerate(dims)]).to("csr")

    q = [qt.basis(4, i) for i in range(4)]

    def embed(m):
        a = np.zeros((4, 4))
        a[1:, 1:] = m
        return qt.Qobj(a)

    nd = [embed(mc.V.T @ np.diag(np.eye(3)[i]) @ mc.V) for i in range(3)]
    h, dist, K, d = mc.electronic(c)
    ex = op(sum(q[i] * q[i].dag() for i in [1, 2, 3]), 0)
    b = op(qt.destroy(c["nc"]), 1)
    src = op(qt.destroy(2), 5)
    sinks = [op(qt.destroy(c["ns"]), j) for j in [3, 4]]
    hstatic = (
        b.dag() * b
        + op(embed(mc.V.T @ h @ mc.V), 0)
        + sum(x * op(ni, 0) for x, ni in zip(c["lambdas"], nd)) * (b + b.dag())
    )
    hd = op(q[0] * q[1].dag() + q[1] * q[0].dag(), 0)
    rloc = cfg.get(
        "rloc", 0.0
    )  # fraccion de emision local por punto: oscuros radian a rloc*Gamma_1, Gamma_1 = 2*gamma/3 (rloc=1: sin subradiancia)
    baths = [np.sqrt(2 * c["gamma"] * (1 - rloc)) * op(q[0] * q[1].dag(), 0)]
    if rloc:
        for i in range(3):
            vi = qt.Qobj(np.r_[0, mc.V[i, :]], dims=[[4], [1]])
            baths.append(np.sqrt(2 * c["gamma"] * rloc / 3) * op(q[0] * vi.dag(), 0))
    fm = cfg.get(
        "fmat"
    )  # matriz radiativa Gamma_ij = Gamma_1 f_ij (tamano finito); sustituye al canal colectivo y a rloc
    if fm is not None:
        mu, U = np.linalg.eigh(np.array(fm, dtype=float))
        baths = []
        for a_ in range(3):
            if mu[a_] > 1e-14:
                la = qt.Qobj(
                    sum(U[i_, a_] * np.r_[0, mc.V[i_, :]] for i_ in range(3)), dims=[[4], [1]]
                )
                baths.append(np.sqrt(2 * c["gamma"] / 3 * mu[a_]) * op(q[0] * la.dag(), 0))
    if c["gphi"]:
        baths.append(np.sqrt(c["gphi"]) * ex)
    if cfg.get("gloc", 0.0):
        baths += [np.sqrt(cfg["gloc"]) * op(nd[i], 0) for i in range(3)]
    energies, eig = np.linalg.eigh(h)
    for hi in range(3):
        for lo in range(hi):
            rate = mc.spectral_rate(eig[:, hi], eig[:, lo], energies[hi] - energies[lo], dist, c)
            khi = qt.Qobj(np.r_[0, mc.V.T @ eig[:, hi]], dims=[[4], [1]])
            klo = qt.Qobj(np.r_[0, mc.V.T @ eig[:, lo]], dims=[[4], [1]])
            baths.append(np.sqrt(rate) * op(klo * khi.dag(), 0))
    baths.append(np.sqrt(c["kappa"]) * b)
    gaps = [c["G1"], c["G2"]]
    cal = [calibrate(c, j, c["nc"]) for j in (0, 1)]
    h0 = [
        hstatic
        - (-gaps[j] - 1) * ex
        + cfg.get("delta", 0.0) * ex
        + sum(d * op(nd[i], 0) for i, d in enumerate(cfg.get("deltas", [0.0, 0.0, 0.0])))
        for j in (0, 1)
    ]  # delta: corrimiento estatico comun de todos los excitones (ruido cuasi-estatico)
    opts = dict(
        atol=c["rtol"] / 100,
        rtol=c["rtol"],
        nsteps=10000000,
        normalize_output=False,
        store_states=False,
        store_final_state=True,
    )
    ident = qt.tensor([qt.qeye(x) for x in dims]).to("csr")
    pr = [op(qt.fock_dm(2, i), 2) for i in [0, 1]]
    top = op(qt.fock_dm(c["nc"], c["nc"] - 1), 1)
    log = []

    def evolve(state, H, t, cc, spectators, label):
        active = [i for i in range(len(dims)) if i not in spectators]
        sd = int(np.prod([dims[i] for i in spectators]))
        red = lambda o: o.ptrace(active) / sd
        ha = H.linear_map(red) if isinstance(H, qt.QobjEvo) else red(H)
        ca = [j.linear_map(red) if isinstance(j, qt.QobjEvo) else red(j) for j in cc]
        z = qt.mesolve(
            ha,
            state.ptrace(active),
            np.linspace(0, t, 9),
            ca,
            e_ops=[red(ident), red(top)],
            options=opts,
        )
        log.append(
            dict(
                stage=label,
                trace_error=float(np.max(abs(np.array(z.expect[0]) - 1))),
                top_mode=float(np.max(np.real(z.expect[1]))),
                wall=time.time() - start,
            )
        )
        print(label, f"wall={time.time()-start:.0f}s", file=sys.stderr, flush=True)
        return qt.tensor(z.final_state, *[qt.fock_dm(dims[i], 0) for i in spectators]).permute(
            np.argsort(active + spectators).tolist()
        )

    def control(j, reverse):
        def gw(t):
            u = (t - W / 2) / tau
            return float(gdesign(-u if reverse else u, cfg["tau"], kap * W0)) / W0

        om = lambda t, args=None: float(cal[j]["omega_of_g"](gw(t)))
        de = lambda t, args=None: float(cal[j]["delta"](cal[j]["omega_of_g"](gw(t))))
        return om, de

    def gterms(j, reverse, kap):
        """Correccion global: L = sqrt(kap)(b - b_-(t)), b_- = parte de b que SUBE la energia (autoestados instantaneos del bloque [electronico x modo]). Devuelve terminos [[op, coef(t)]] y la rejilla."""
        rd = 2 * c["ns"] * c["ns"] * 2
        hr0 = h0[j].ptrace([0, 1]).full() / rd
        hdr = hd.ptrace([0, 1]).full() / rd
        exr = ex.ptrace([0, 1]).full() / rd
        br = b.ptrace([0, 1]).full() / rd
        om, de = control(j, reverse)
        tg = np.linspace(0, W, 261)
        mats = []
        for t in tg:
            ev, U = np.linalg.eigh(hr0 + om(t) * hdr + de(t) * exr)
            Bd = U.conj().T @ br @ U
            keep = (ev[None, :] - ev[:, None]) > -1e-9
            mats.append(U @ (Bd * (~keep)) @ U.conj().T)
        mats = np.array(mats)
        n = br.shape[0]
        terms = []
        rest = [qt.qeye(2), qt.qeye(c["ns"]), qt.qeye(c["ns"]), qt.qeye(2)]
        for a_ in range(n):
            for b_ in range(n):
                arr = mats[:, a_, b_]
                if np.max(abs(arr)) > cfg.get("gthr", 1e-5):
                    E = np.zeros((n, n))
                    E[a_, b_] = 1
                    terms.append(
                        [
                            -np.sqrt(kap)
                            * qt.tensor(qt.Qobj(E, dims=[[4, c["nc"]], [4, c["nc"]]]), *rest).to(
                                "csr"
                            ),
                            arr,
                        ]
                    )
        print(
            "gterms",
            j,
            reverse,
            len(terms),
            "max|b_-|",
            float(np.max(abs(mats))),
            file=sys.stderr,
            flush=True,
        )
        return terms, tg

    def craman(j, reverse):
        if not cfg.get("craman"):
            return []
        om, de = control(j, reverse)
        out = []
        for k in (0, 1):
            w = 1.0 + gaps[j] - gaps[k]
            carrier_scale = cfg.get("craman_scale", 1.0)
            scale = carrier_scale if k == j else cfg.get("craman_scale_spect", carrier_scale)
            rate = mc.spectral_rate(mc.V[:, 0], mc.V[:, 1 + k], w, dist, c) * scale
            coef = lambda t, args=None, r=rate, om=om, g=gaps[j]: math.sqrt(r) * math.sin(
                0.5 * math.atan(2 * om(t) / (1 + g))
            )
            out.append(qt.QobjEvo([op(q[0] * q[2 + k].dag(), 0), coef]))
            print("craman", j, k, "w", round(w, 3), "rate/w_b", rate, file=sys.stderr, flush=True)
        return out

    def capture(state, j):
        u = op(qt.sigmax(), 5) * pr[j] + ident - pr[j]
        state = u * state * u.dag()
        gs = lambda t, args=None: math.sqrt((1 + math.tanh((t - W / 2) / tau)) / tau)
        om, de = control(j, False)
        H = qt.QobjEvo(
            [
                h0[j] + src.dag() * src,
                [hd, om],
                [ex, de],
                [-0.5j * np.sqrt(c["kin"]) * (b.dag() * src - src.dag() * b), gs],
            ]
        )
        if cfg.get("gcap"):
            tm, tg = gterms(j, False, c["kin"])
            Lc = qt.QobjEvo([[src, gs], np.sqrt(c["kin"]) * b] + tm, tlist=tg)
        else:
            Lc = qt.QobjEvo([[src, gs], np.sqrt(c["kin"]) * b])
        state = evolve(state, H, W, [Lc] + baths + craman(j, False), [3, 4], f"cap{j+1}")
        return qt.tensor(state.ptrace([0, 1, 2, 3, 4]), qt.fock_dm(2, 0))

    def read(state, j, first):
        a = sinks[j]
        gk = lambda t, args=None: math.sqrt((1 - math.tanh((t - W / 2) / tau)) / tau)
        om, de = control(j, True)
        H = qt.QobjEvo(
            [
                h0[j] + a.dag() * a,
                [hd, om],
                [ex, de],
                [-0.5j * np.sqrt(c["kout"]) * (a.dag() * b - b.dag() * a), gk],
            ]
        )
        if cfg.get("gcap"):
            tm, tg = gterms(j, True, c["kout"])
            Lc = qt.QobjEvo([[a, gk], np.sqrt(c["kout"]) * b] + tm, tlist=tg)
        else:
            Lc = qt.QobjEvo([[a, gk], np.sqrt(c["kout"]) * b])
        return evolve(
            state, H, W, [Lc] + baths + craman(j, True), [4 - j, 5] if first else [5], f"read{j+1}"
        )

    r = qt.tensor(
        qt.fock_dm(4, 0),
        qt.fock_dm(c["nc"], 0),
        qt.ket2dm((qt.basis(2, 0) + qt.basis(2, 1)).unit()),
        qt.fock_dm(c["ns"], 0),
        qt.fock_dm(c["ns"], 0),
        qt.fock_dm(2, 0),
    )
    r = capture(r, 0)
    r = capture(r, 1)
    stored = [float(np.real((op(q[2 + j] * q[2 + j].dag(), 0) * r).tr())) * 2 for j in (0, 1)]
    if cfg.get("wglobal"):
        # ecuacion maestra global (T=0, espectro plano kin): saltos entre autoestados vestidos del bloque [electronico x modo], solo con E_j > E_i (emision)
        nT = 4 * c["nc"]
        hr = h0[1].ptrace([0, 1]) / (2 * c["ns"] * c["ns"] * 2)
        ev, U = np.linalg.eigh(hr.full())
        bm = op(qt.destroy(c["nc"]), 1).ptrace([0, 1]) / (2 * c["ns"] * c["ns"] * 2)
        Bd = U.conj().T @ bm.full() @ U  # b en la base vestida: <i|b|j>
        rest = [qt.qeye(2), qt.qeye(c["ns"]), qt.qeye(c["ns"]), qt.qeye(2)]
        glob = []
        for i in range(nT):
            for j in range(nT):
                if ev[j] - ev[i] > 1e-9 and abs(Bd[i, j]) > 1e-9:
                    J = np.zeros((nT, nT), complex)
                    J[i, j] = (
                        np.sqrt(c["kin"])
                        * Bd[i, j]
                        / np.sqrt(
                            1.0 + (2.0 * (ev[j] - ev[i] - 1.0) / cfg["wbw"]) ** 2
                            if cfg.get("wbw")
                            else 1.0
                        )
                    )
                    glob.append(
                        qt.tensor(
                            qt.Qobj(U @ J @ U.conj().T, dims=[[4, c["nc"]], [4, c["nc"]]]), *rest
                        ).to("csr")
                    )
        r = evolve(r, h0[1], T, baths + glob, [3, 4, 5], "wait")
    else:
        r = evolve(
            r, h0[1], T, baths + [np.sqrt(c["kin"] * cfg.get("wleak", 1.0)) * b], [3, 4, 5], "wait"
        )
    first, second = (0, 1) if cfg["order"] == "FIFO" else (1, 0)
    r = read(r, first, True)
    r = read(r, second, False)
    rho = r.ptrace([2, 3, 4])
    diag = np.real(rho.diag()).reshape(2, c["ns"], c["ns"])
    ket = lambda rr, x, y: qt.tensor(qt.basis(2, rr), qt.basis(c["ns"], x), qt.basis(c["ns"], y))
    k0, k1 = ket(0, 1, 0), ket(1, 0, 1)
    aa = float(np.real(k0.dag() * rho * k0))
    bb = float(np.real(k1.dag() * rho * k1))
    coh = complex(k0.dag() * rho * k1)
    s = float(sum(diag[rr, x, 1 - x] for rr in [0, 1] for x in [0, 1]))
    f = (aa + bb) / 2 + abs(coh)
    multi = float(
        sum(diag[:, x, y].sum() for x in range(c["ns"]) for y in range(c["ns"]) if x + y >= 2)
    )
    arr = r.full()
    mineig = float(eigh((arr + arr.conj().T) / 2, subset_by_index=[0, 0], check_finite=False)[0][0])
    kets = [
        ket(0, 1, 0),
        ket(0, 0, 1),
        ket(1, 1, 0),
        ket(1, 0, 1),
    ]  # R=0 temprano, R=0 tardio, R=1 temprano, R=1 tardio
    rho4 = np.array([[complex(ki.dag() * rho * kj) for kj in kets] for ki in kets])
    return dict(
        rho4_re=rho4.real.tolist(),
        rho4_im=rho4.imag.tolist(),
        cfg=cfg,
        F=f,
        s=s,
        Fh=f / s,
        a=aa,
        b=bb,
        c_abs=abs(coh),
        coh_re=coh.real,
        coh_im=coh.imag,
        vis=abs(coh) / math.sqrt(aa * bb),
        stored=stored,
        multiphonon=multi,
        mineig=mineig,
        trace=float(np.real(r.tr())),
        stages=log,
        bound=(c["kin"] / kap) ** 2,
        omega_max=[
            float(
                cal[j]["omega_of_g"](
                    max(float(gdesign(u, cfg["tau"], kap * W0)) for u in np.linspace(-3, 3, 601))
                    / W0
                )
            )
            for j in (0, 1)
        ],
        cal=[{k: v for k, v in x.items() if isinstance(v, float)} for x in cal],
        seconds=time.time() - start,
    )


if __name__ == "__main__":
    print(json.dumps(run(json.loads(sys.argv[1]))), flush=True)
