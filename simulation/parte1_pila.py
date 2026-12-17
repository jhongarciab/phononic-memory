"""Simulate the two slot-selective Raman maps using the pulse peaks from the full write and read sequence."""

import sys, math, os
from multiprocessing import Pool
import numpy as np
import qutip as qt

W0 = 2 * math.pi * 100e9
KAPPA = 1 / 5000
GAMMA = 1.5 * (1 / 0.67e-9) / W0
GPHI = 2 / 30e-9 / W0
LAM = tuple(0.5 * value for value in (0.2, 0.130264181, -0.101471615))
import json as _js, os as _os
import matched_channel as _mc

_J = 0.10
G1P, G2P = 1.25 * _J, 3 * _J
_c = _mc.DEFAULT | dict(G1=G1P, G2=G2P, geometry="line", separation_nm=11.2827, fb_GHz=100.0)
_h, _dist, _K, _d = _mc.electronic(_c)
_E, _U = np.linalg.eigh(_h)  # orden: D2, D1, B
RATES = (
    _mc.spectral_rate(_U[:, 2], _U[:, 1], _E[2] - _E[1], _dist, _c),
    _mc.spectral_rate(_U[:, 2], _U[:, 0], _E[2] - _E[0], _dist, _c),
    _mc.spectral_rate(_U[:, 1], _U[:, 0], _E[1] - _E[0], _dist, _c),
)  # B->D1, B->D2, D1->D2
_tr = [_js.loads(l) for l in open("traza_100GHz_tphi30.jsonl")]
OMS = _tr[0]["res"]["omega_max"]
OPTS = {"rtol": 1e-9, "atol": 1e-11, "nsteps": 1000000}
NC = 3

e = [qt.basis(4, i) for i in range(4)]  # 0=G, 1=B, 2=D1, 3=D2
v = {
    1: np.ones(3) / np.sqrt(3),
    2: np.array([0, 1, -1]) / np.sqrt(2),
    3: np.array([2, -1, -1]) / np.sqrt(6),
}
I = qt.qeye(NC)
b = qt.tensor(qt.qeye(4), qt.destroy(NC))
P = [qt.tensor(x * x.dag(), I) for x in e]
nd = [
    qt.tensor(sum(v[a][i] * v[c][i] * e[a] * e[c].dag() for a in (1, 2, 3) for c in (1, 2, 3)), I)
    for i in range(3)
]
E = {1: 0.0, 2: -G1P, 3: -G2P}
Hphon = b.dag() * b + sum(LAM[i] * nd[i] * (b + b.dag()) for i in range(3))
Hd = qt.tensor(e[0] * e[1].dag() + e[1] * e[0].dag(), I)


def collapse(chi=1.0):
    c = [np.sqrt(KAPPA) * b, np.sqrt(2 * GAMMA) * qt.tensor(e[0] * e[1].dag(), I)]
    for (hi, lo), r in zip(((1, 2), (1, 3), (2, 3)), RATES):
        c.append(np.sqrt(r) * qt.tensor(e[lo] * e[hi].dag(), I))
    if chi < 1:
        c += [np.sqrt(GPHI * (1 - chi)) * ni for ni in nd]
    if chi > 0:
        c.append(np.sqrt(GPHI * chi) * (P[1] + P[2] + P[3]))
    return c


TIMES = np.linspace(0, 300, 601)


def _dstar(G, Om):
    d = 0.0
    for _ in range(60):
        D_ = 1 + G + d
        d = (D_ - np.sqrt(D_ * D_ + 4 * Om * Om)) / 2
    return d


DETS = {
    s_: np.linspace(_dstar(G_, OMS[s_ - 2]) - 0.09, _dstar(G_, OMS[s_ - 2]) + 0.09, 91)
    for s_, G_ in ((2, G1P), (3, G2P))
}


def run_map(args):
    slot, d2 = args
    wl = E[slot] - 1 - d2
    H = Hphon + sum((E[k] - wl) * P[k] for k in (1, 2, 3)) + OMS[slot - 2] * Hd
    rho0 = qt.tensor(e[0], qt.basis(NC, 1)).proj()
    res = qt.mesolve(
        H, rho0, TIMES, collapse(1.0), e_ops=[P[slot], P[5 - slot], P[1]], options=OPTS
    )
    return slot, d2, [np.real(x) for x in res.expect]


def main_map():
    jobs = [(s, d) for s in (2, 3) for d in DETS[s]]
    out = {}
    with Pool(int(os.environ.get("MEMORY_WORKERS", "2"))) as p:
        for slot, d2, ex in p.imap_unordered(run_map, jobs):
            out[(slot, round(d2, 9))] = ex
    pop, cross, bright, dets, optd, optt = [], [], [], [], [], []
    for s in (2, 3):
        A = np.array([out[(s, round(d, 9))][0] for d in DETS[s]])
        pop.append(A)
        cross.append(np.array([out[(s, round(d, 9))][1] for d in DETS[s]]))
        bright.append(np.array([out[(s, round(d, 9))][2] for d in DETS[s]]))
        dets.append(DETS[s])
        i, k = np.unravel_index(np.argmax(A), A.shape)
        optd.append(DETS[s][i])
        optt.append(TIMES[k])
        print(
            f"slot D{s-1}: max P={A[i, k]:.4f} at delta2={DETS[s][i]:.4f}, t={TIMES[k]:.1f}",
            flush=True,
        )
    np.savez_compressed(
        "raman_write_map_final.npz",
        deltas1=dets[0],
        deltas2=dets[1],
        times=TIMES,
        pop1=pop[0],
        pop2=pop[1],
        cross1=cross[0],
        cross2=cross[1],
        bright1=bright[0],
        bright2=bright[1],
        omega=np.array(OMS),
        opt_detuning=np.array(optd),
        opt_duration=np.array(optt),
        params=np.array([KAPPA, GAMMA, GPHI, *LAM]),
    )


if __name__ == "__main__":
    main_map()
