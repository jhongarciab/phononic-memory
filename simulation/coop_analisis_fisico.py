"""Fit the error law using the simulated training cases and report held-out errors and bootstrap uncertainties."""

import json, math, sys, collections
import numpy as np

G0 = 0.0946


def feat(r):
    g = G0 * r["ls"]
    x = 0.5 * (r["omega_max"][0] / 1.125 + r["omega_max"][1] / 1.30)
    Tinv = r["gphi"] / 2
    return g, x, [1.0, g, x * r["GB"] / g, Tinv / (x * g), r["kint"] / (x * g)]


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    bad = [r for r in rows if not r["ok"]]
    rows = [r for r in rows if r["ok"]]
    sat = [r for r in rows if max(r["omega_max"]) > 0.89]
    rows = [r for r in rows if max(r["omega_max"]) <= 0.89]
    tr = [r for r in rows if r["tag"] not in ("holdout", "local_puro")]
    ho = [r for r in rows if r["tag"] == "holdout"]
    lp = [r for r in rows if r["tag"] == "local_puro"]

    def fit(S, cap=None):
        S = [r for r in S if cap is None or 1 - r["F"] < cap]
        X = np.array([feat(r)[2] for r in S])
        y = np.array([1 - r["F"] for r in S])
        co, *_ = np.linalg.lstsq(X, y, rcond=None)
        return co, S

    out = {}
    for name, cap in (("todo", None), ("eps<0.5", 0.5), ("eps<0.3", 0.3)):
        co, S = fit(tr, cap)
        pred = lambda r: float(np.dot(co, feat(r)[2]))
        res_tr = np.array([1 - r["F"] - pred(r) for r in S])
        H = [r for r in ho if cap is None or 1 - r["F"] < cap]
        res_ho = np.array([1 - r["F"] - pred(r) for r in H])
        pids = sorted({r["pid"] for r in S})
        rng = np.random.default_rng(1)
        bs = []
        for _ in range(300):
            pick = rng.choice(pids, len(pids))
            SS = [r for p in pick for r in S if r["pid"] == p]
            X = np.array([feat(r)[2] for r in SS])
            y = np.array([1 - r["F"] for r in SS])
            bs.append(np.linalg.lstsq(X, y, rcond=None)[0])
        bs = np.array(bs)
        out[name] = dict(
            coef=dict(zip(("e0", "e1", "A", "B", "C"), co.tolist())),
            err=dict(zip(("e0", "e1", "A", "B", "C"), bs.std(0).tolist())),
            n_ajuste=len(S),
            rms_ajuste=float(np.sqrt((res_tr**2).mean())),
            max_ajuste=float(abs(res_tr).max()),
            n_prueba=len(H),
            rms_prueba=float(np.sqrt((res_ho**2).mean())) if len(H) else None,
            max_prueba=float(abs(res_ho).max()) if len(H) else None,
            sesgo_prueba=float(res_ho.mean()) if len(H) else None,
        )
    # minimos en x por punto
    co = np.array([out["eps<0.5"]["coef"][k] for k in ("e0", "e1", "A", "B", "C")])
    e0, e1, A, B, C = co
    P = collections.defaultdict(list)
    for r in rows:
        P[r["pid"]].append(r)
    pts = []
    for pid, S in sorted(P.items()):
        S.sort(key=lambda r: feat(r)[1])
        xs = [feat(r)[1] for r in S]
        es = [1 - r["F"] for r in S]
        i = int(np.argmin(es))
        r = S[i]
        g = G0 * r["ls"]
        Tinv = r["gphi"] / 2
        xstar = (
            math.sqrt((B * Tinv + C * r["kint"]) / (A * r["GB"])) if r["GB"] > 0 else float("inf")
        )
        Cc = (
            g * g / (r["GB"] * (Tinv + (C / B) * r["kint"]))
            if (Tinv + r["kint"]) > 0
            else float("inf")
        )
        xo = min(max(xstar, 0.1), 0.55)
        law = e0 + e1 * g + A * xo * r["GB"] / g + (B * Tinv + C * r["kint"]) / (xo * g)
        pts.append(
            dict(
                pid=pid,
                tag=r["tag"],
                ls=r["ls"],
                g_GB=g / r["GB"],
                gTphi=(g / Tinv if Tinv else None),
                g_kint=g / r["kint"],
                C=Cc,
                x_star_ley=xstar,
                x_min_sim=xs[i],
                borde=("bajo" if i == 0 else "alto" if i == len(S) - 1 else "interior"),
                eps_min_sim=es[i],
                eps_ley=law,
                eps_ley_C=e0 + e1 * g + 2 * math.sqrt(A * B / Cc),
                xs=xs,
                eps=es,
                s=[q["s"] for q in S],
            )
        )
    out["puntos"] = pts
    out["saturadas"] = len(sat)
    out["fallidas"] = len(bad)
    out["local_puro"] = [
        dict(gTphi=G0 * r["ls"] / (r["gphi"] / 2), x=feat(r)[1], F=r["F"]) for r in lp
    ]
    AB = A * B
    out["umbral"] = {
        f"eps<={e}": (4 * AB / (e - e0 - e1 * 0.0286) ** 2 if e > e0 + e1 * 0.0286 else None)
        for e in (0.1, 0.2, 0.3)
    }
    out["umbral_sin_e0"] = {f"eps-e0<={e}": 4 * AB / e**2 for e in (0.1, 0.2)}
    json.dump(out, open("coop_resumen.json", "w"), indent=1)
    md = ["# Validacion de la cooperatividad combinada", ""]
    for name in ("todo", "eps<0.5", "eps<0.3"):
        o = out[name]
        md.append(
            f"- Ajuste [{name}]: "
            + ", ".join(f"{k}={o['coef'][k]:.3f}±{o['err'][k]:.3f}" for k in o["coef"])
            + f"; n={o['n_ajuste']}, rms={o['rms_ajuste']:.3f}, max={o['max_ajuste']:.3f}; prueba n={o['n_prueba']}, rms={o['rms_prueba']}, max={o['max_prueba']}, sesgo={o['sesgo_prueba']}"
        )
    md += [
        "",
        f"Saturadas (Omega>0.89): {len(sat)}; fallidas: {len(bad)}. Umbrales: {out['umbral']} ; sin e0: {out['umbral_sin_e0']}",
        "",
        "| pid | tag | g/Γ_B | g·T_φ | g/κ_int | 𝒞 | x* (ley) | x del mínimo (sim) | ε_min sim | ε ley (min x≤0.55) | ε ley con 𝒞 | ε(x) sim |",
        "|" + "---|" * 12,
    ]
    for p in pts:
        md.append(
            f"| {p['pid']} | {p['tag']} | {p['g_GB']:.3g} | {p['gTphi'] if p['gTphi'] is None else round(p['gTphi'],1)} | {p['g_kint']:.3g} | {p['C']:.3g} | {p['x_star_ley']:.2f} | {p['x_min_sim']:.2f} ({p['borde']}) | {p['eps_min_sim']:.3f} | {p['eps_ley']:.3f} | {p['eps_ley_C']:.3f} | "
            + " ".join(f"{e:.3f}" for e in p["eps"])
            + " |"
        )
    open("coop_resumen.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
