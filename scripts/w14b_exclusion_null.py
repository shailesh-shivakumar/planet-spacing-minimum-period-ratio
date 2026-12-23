"""W14b: finer exclusion-null tests: c grid, per multiplicity, Hill-unit exclusion, packing fraction,
and a chi2 over the four statistics (r, rho, C, sd_u) using bootstrap sds."""
import numpy as np, pandas as pd
from common import *
from w14_exclusion_null import stats_of, null_systems, rng

KEYS = ["r", "rho", "C", "sd_u"]


def chi2(so, sn, sd):
    return sum(((so[k] - sn[k]) / sd[k]) ** 2 for k in KEYS)


def hill_null(df, cH, nrep=30, maxtry=2000):
    out = []
    for _, g in df.groupby("sys"):
        if len(g) < 3: continue
        P = g.P.values; x = np.log(P); M = mass_from_radius(g.R.values); ms = g.mstar.values[0]
        Mi = M[1:-1]
        for _ in range(nrep):
            for t in range(maxtry):
                z = np.sort(rng.uniform(x[0], x[-1], len(x) - 2))
                order = np.argsort(rng.random(len(Mi)))  # interior masses randomly re-ordered
                xx = np.concatenate([[x[0]], z, [x[-1]]]); mm = np.concatenate([[M[0]], Mi[order], [M[-1]]])
                pp = np.exp(xx)
                dH = mutual_hill(pp[:-1], pp[1:], mm[:-1], mm[1:], ms)
                if np.all(dH >= cH): break
            else:
                continue
            out.append(xx)
    return out


if __name__ == "__main__":
    lines = []
    df = lissauer_systems()
    obs = [np.log(g.P.values) for _, g in df.groupby("sys") if len(g) >= 3]
    so = stats_of(obs)
    bs = [stats_of([obs[i] for i in rng.integers(0, len(obs), len(obs))]) for _ in range(300)]
    sd = {k: np.std([b[k] for b in bs]) for k in so}
    lines.append("observed " + " ".join(f"{k}={so[k]:.3f}+-{sd[k]:.3f}" for k in KEYS))
    for c in [1.35, 1.4, 1.42, 1.44, 1.46, 1.48, 1.5, 1.52, 1.55]:
        sn = stats_of(null_systems(obs, c, nrep=100))
        lines.append(f"lnP c={c:.2f}: " + " ".join(f"{k}={sn[k]:.3f}" for k in KEYS) + f"  chi2={chi2(so, sn, sd):.2f}")
        print(lines[-1], flush=True)
    # per multiplicity at c=1.46
    for n in [3, 4, 5]:
        ob = [x for x in obs if (len(x) == n if n < 5 else len(x) >= 5)]
        s1 = stats_of(ob); s2 = stats_of(null_systems(ob, 1.46, nrep=100))
        lines.append(f"n={n}{'+' if n == 5 else ''} ({len(ob)} sys): obs " + " ".join(f"{k}={s1[k]:.3f}" for k in KEYS) +
                     " | null " + " ".join(f"{k}={s2[k]:.3f}" for k in KEYS)); print(lines[-1], flush=True)
    # packing fraction
    phi = np.array([(len(x) - 1) * np.log(1.46) / (x[-1] - x[0]) for x in obs])
    lines.append(f"packing fraction (n-1) ln1.46 / span: median {np.median(phi):.2f}, IQR {np.percentile(phi, 25):.2f}-{np.percentile(phi, 75):.2f}")
    print(lines[-1])
    # Hill-unit exclusion
    for cH in [6, 8, 10, 12, 14]:
        sn = stats_of(hill_null(df, cH))
        lines.append(f"Hill cH={cH}: " + " ".join(f"{k}={sn[k]:.3f}" for k in KEYS) + f"  chi2={chi2(so, sn, sd):.2f}")
        print(lines[-1], flush=True)
    (RES / "w14b_exclusion_null.txt").write_text("\n".join(lines))
