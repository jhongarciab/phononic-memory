"""Electronic geometry and bulk deformation-potential rates for the three-dot model."""

import numpy as np

HB = 1.054571817e-34
EV = 1.602176634e-19
KB = 1.380649e-23
V = np.column_stack(
    (np.ones(3) / np.sqrt(3), np.array([0, 1, -1]) / np.sqrt(2), np.array([2, -1, -1]) / np.sqrt(6))
)
DEFAULT = dict(
    nc=2,
    ns=2,
    T=2000.0,
    kin=0.01,
    kout=0.01,
    kappa=0.001,
    gamma=0.0002,
    gphi=0.0004,
    chi=1.0,
    fb_GHz=100.0,
    temperature_K=0.0,
    intrinsic_ports=True,
    rate_model="legacy",
    geometry="triangle",
    ell_over_d=None,
    disorder_kind="none",
    disorder=0.0,
    seed=0,
    recalibrate=False,
    vacuum=False,
    rtol=1e-9,
    tau12=100.0,
    radiative_local=0.0,
    pulse_scale=1.0,
)


def bose(w, c):
    if c["temperature_K"] == 0:
        return 0.0
    x = HB * 2 * np.pi * c["fb_GHz"] * 1e9 * abs(w) / (KB * c["temperature_K"])
    return 0.0 if x > 700 else 1 / np.expm1(x)


def electronic(c):
    h = V @ np.diag([0.0, -c.get("G1", 0.35), -c.get("G2", 0.6)]) @ V.T
    rng = np.random.default_rng(c["seed"])
    if c["disorder_kind"] == "site":
        z = rng.normal(size=3)
        z -= z.mean()
        z /= np.sqrt(np.mean(z * z))
        h += np.diag(c["disorder"] * z)
    elif c["disorder_kind"] == "exchange":
        z = rng.normal(size=3)
        z /= np.sqrt(np.mean(z * z))
        for val, (i, j) in zip(z, [(0, 1), (0, 2), (1, 2)]):
            h[i, j] *= 1 + c["disorder"] * val
            h[j, i] = h[i, j]
    # Geometry reproduces ideal h off-diagonals for isotropic positive J=C/r^3.
    # Triangle assumes parallel dipoles perpendicular to its plane; no strain-mode solution.
    d = 6e-9 * (0.13 / (0.2 * HB * 2 * np.pi * c["fb_GHz"] * 1e9 / EV * 1e3)) ** (1 / 3)
    if c["geometry"] == "triangle":
        s = (0.2 / 0.075) ** (1 / 3) / 2
        xyz = d * np.array([[0.0, 0, 0], [np.sqrt(1 - s * s), s, 0], [np.sqrt(1 - s * s), -s, 0]])
    else:
        d = c.get("separation_nm", d * 1e9) * 1e-9
        xyz = d * np.array([[0.0, 0, 0], [1, 0, 0], [-1, 0, 0]])
    dist = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    if c["ell_over_d"] is None:
        K = (1 - c["chi"]) * np.eye(3) + c["chi"] * np.ones((3, 3))
    else:
        K = np.exp(-(dist**2) / (2 * (c["ell_over_d"] * d) ** 2))
    return h, dist, K, d


def spectral_rate(va, vb, w, dist, c):
    w0 = 2 * np.pi * c["fb_GHz"] * 1e9
    omega = w * w0
    q = omega / 5110.0
    ff = 7 * EV * np.exp(-((q * 3e-9) ** 2) / 4) + 3.5 * EV * np.exp(-((q * 3e-9 / 1.15) ** 2) / 4)
    jw = ff**2 * omega**3 / (4 * np.pi**2 * HB * 5370 * 5110**5)
    m = va * vb
    fac = float(m @ np.sinc(q * dist / np.pi) @ m)
    return max(0.0, 2 * np.pi * jw * fac / w0)
