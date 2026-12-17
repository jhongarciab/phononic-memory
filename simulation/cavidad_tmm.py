"""Modo longitudinal 1D de una cavidad acustica plana GaAs/AlAs a 100 GHz (matriz de transferencia).
Estructura (z hacia abajo): superficie libre | N_t x (GaAs/AlAs) | espaciador GaAs 3*lambda/2 (antinodo en el centro) | N_b x (AlAs/GaAs) | sustrato GaAs (puerto).
Calcula el modo cuasinormal (omega complejo, onda saliente al sustrato), su perfil de deformacion, kappa_u/omega_b frente a N_b,
la banda prohibida de la superred infinita y la energia en el espaciador bajo excitacion desde el sustrato.
Escribe cavidad_tmm.npz."""

import numpy as np
from scipy.optimize import fsolve

F0 = 100e9
W0 = 2 * np.pi * F0
SPACER = (
    1.5  # espaciador en unidades de lambda_GaAs; con 1.0 el punto 2 queda a 4.6 nm de la interfaz
)
MAT = {"GaAs": (5317.0, 4730.0), "AlAs": (3760.0, 5650.0)}  # rho [kg/m3], v_LA[001] [m/s]
lam = lambda m: MAT[m][1] / F0
Z = lambda m: MAT[m][0] * MAT[m][1]


def layers(Nt, Nb):
    L = []
    for _ in range(Nt):
        L += [("GaAs", lam("GaAs") / 4), ("AlAs", lam("AlAs") / 4)]
    L += [("GaAs", SPACER * lam("GaAs"))]
    for _ in range(Nb):
        L += [("AlAs", lam("AlAs") / 4), ("GaAs", lam("GaAs") / 4)]
    return L


def M(m, t, w):
    k = w / MAT[m][1]
    z = Z(m)
    return np.array(
        [[np.cos(k * t), np.sin(k * t) / (w * z)], [-w * z * np.sin(k * t), np.cos(k * t)]],
        dtype=complex,
    )


def propagate(L, w, n=0):
    """(u, sigma) desde la superficie libre (u=1, sigma=0); con n>0 devuelve tambien el perfil muestreado."""
    s = np.array([1.0, 0.0], dtype=complex)
    zs, us, ss, ms = [], [], [], []
    z0 = 0.0
    for m, t in L:
        if n:
            for x in np.linspace(0, t, max(int(n * t * 1e9), 4), endpoint=False):
                v = M(m, x, w) @ s
                zs.append(z0 + x)
                us.append(v[0])
                ss.append(v[1])
                ms.append(m)
        s = M(m, t, w) @ s
        z0 += t
    return s, (np.array(zs), np.array(us), np.array(ss), ms)


def qnm(Nt, Nb):
    L = layers(Nt, Nb)
    zs = Z("GaAs")

    def res(p):
        w = (p[0] + 1j * p[1]) * W0
        s, _ = propagate(L, w)
        r = (s[1] - 1j * w * zs * s[0]) / (abs(s[1]) + abs(w * zs * s[0]))
        return [r.real, r.imag]

    p = fsolve(res, [1.0, -0.005], xtol=1e-13)
    return p[0] + 1j * p[1], L


NT = 10
NB = np.arange(1, 9)
kap = []
for nb in NB:
    w, _ = qnm(NT, nb)
    kap.append(-2 * w.imag / w.real)
kap = np.array(kap)
nb_d = int(NB[np.argmin(abs(np.log(kap / 0.02)))])
w, L = qnm(NT, nb_d)
_, (z, u, sig, ms) = propagate(L, w * W0, n=200)
# deformacion eps = du/dz = sigma/(rho v^2); fase global para que sea real en el espaciador
eps = sig / np.array([MAT[m][0] * MAT[m][1] ** 2 for m in ms])
zsp0 = sum(t for _, t in L[: 2 * NT])
zsp1 = zsp0 + SPACER * lam("GaAs")
ins = (z >= zsp0) & (z <= zsp1)
eps = eps * np.exp(-1j * np.angle(eps[ins][np.argmax(abs(eps[ins]))]))
eps = eps / np.max(abs(eps[ins]))
# banda prohibida de la superred infinita
f = np.linspace(40e9, 160e9, 4001)
wf = 2 * np.pi * f
ka, kb = wf / MAT["GaAs"][1] * lam("GaAs") / 4, wf / MAT["AlAs"][1] * lam("AlAs") / 4
x = Z("GaAs") / Z("AlAs")
rhs = np.cos(ka) * np.cos(kb) - 0.5 * (x + 1 / x) * np.sin(ka) * np.sin(kb)
stop = abs(rhs) > 1


# energia en el espaciador bajo onda incidente desde el sustrato (normalizada)
def spacer_energy(wr):
    s, (zz, uu, ss, mm) = propagate(L, wr, n=60)
    zg = Z("GaAs")
    uend, send = s
    # descomponer en el sustrato: u = A e^{ikz} + B e^{-ikz}, sigma = i w Z (A e^{ikz} - B e^{-ikz}); amplitud incidente B (sube)
    Bin = 0.5 * (uend - send / (1j * wr * zg))
    m = (zz >= zsp0) & (zz <= zsp1)
    return np.mean(
        abs(uu[m] / Bin) ** 2 * wr**2
        + abs(ss[m] / Bin) ** 2 / (MAT["GaAs"][0] * MAT["GaAs"][1] ** 2) / MAT["GaAs"][0]
    )


fe = np.linspace(80e9, 120e9, 81)
E = np.array([spacer_energy(2 * np.pi * ff) for ff in fe])
E /= E.max()
np.savez(
    "cavidad_tmm.npz",
    NB=NB,
    kap=kap,
    nb_d=nb_d,
    NT=NT,
    wq=np.array([w.real, w.imag]),
    z=z,
    eps=eps.real,
    eps_im=eps.imag,
    mats=np.array([m == "AlAs" for m in ms]),
    zsp0=zsp0,
    zsp1=zsp1,
    f=f,
    stop=stop,
    fe=fe,
    E=E,
    lamGaAs=lam("GaAs"),
)
print("kappa_u/w_b vs N_b:", dict(zip(NB.tolist(), np.round(kap, 4).tolist())))
print(
    "N_b design",
    nb_d,
    "omega/w0",
    w,
    "Q_u",
    w.real / (-2 * w.imag),
    "max|Im eps|/max|Re eps| in spacer",
    np.max(abs(eps.imag[ins])),
)
print("spacer", zsp0 * 1e9, zsp1 * 1e9, "nm; lambda_GaAs", lam("GaAs") * 1e9)
