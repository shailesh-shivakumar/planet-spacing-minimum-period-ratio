"""W14: is "regular spacing" explained by random placement plus an exclusion zone?

Null (per observed system): keep the innermost and outermost planets; place the n-2 interior planets
independently log-uniform subject to period ratio >= c between all adjacent planets (hard-core gas,
sampled exactly via the Tonks transformation). Compare statistics with the observed systems:
  <r>  consecutive log-gap ratio (min/max)
  rho  Spearman correlation of adjacent period ratios (Weiss et al. 2018 style; pairs with P ratio < 4 only, as Weiss)
  rho_all  same without the P<4 cut
  C    gap complexity (Gilbert & Fabrycky 2020), n>=3
  sd_u fractional position of middle planets
Also a Hill-unit version: exclusion Delta_H >= c_H (masses from radii), via rejection sampling.
"""
import numpy as np, pandas as pd
from scipy import stats
from common import *

rng = np.random.default_rng(3)


def gap_complexity(P):
    """Gilbert & Fabrycky 2020: C = -K (sum p ln p) (sum (p - 1/n)^2) with p = normalised log period ratios."""
    pr = np.log(P[1:] / P[:-1]); p = pr / pr.sum(); n = len(p)
    if n < 2: return np.nan
    H = -np.sum(p * np.log(p)); D = np.sum((p - 1 / n) ** 2)
    Cmax = {2: 0.106, 3: 0.212, 4: 0.291, 5: 0.350, 6: 0.398, 7: 0.437, 8: 0.469, 9: 0.497}.get(n, 0.5)
    return H * D / Cmax


def stats_of(systems):
    r, a, b, a_all, b_all, C, u = [], [], [], [], [], [], []
    for x in systems:
        d = np.diff(x)
        if len(d) >= 2:
            r += list(np.minimum(d[:-1], d[1:]) / np.maximum(d[:-1], d[1:]))
            for i in range(len(d) - 1):
                a_all.append(d[i]); b_all.append(d[i + 1])
                if d[i] < np.log(4) and d[i + 1] < np.log(4):
                    a.append(d[i]); b.append(d[i + 1])
            C.append(gap_complexity(np.exp(x)))
            for j in range(1, len(x) - 1):
                u.append((x[j] - x[j - 1]) / (x[j + 1] - x[j - 1]))
    return dict(r=np.mean(r), rho=stats.spearmanr(a, b)[0], rho_all=stats.spearmanr(a_all, b_all)[0],
                C=np.nanmedian(C), sd_u=np.std(u))


def tonks_interior(x0, x1, m, h):
    """m interior points between x0 and x1 with all adjacent spacings >= h (exact, uniform over allowed set)."""
    free = (x1 - x0) - (m + 1) * h
    if free < 0: return None
    u = np.sort(rng.uniform(0, free, m))
    return x0 + h * np.arange(1, m + 1) + u


def null_systems(obs, c, nrep=50):
    h = np.log(c); out = []
    for x in obs:
        n = len(x)
        if n < 3: continue
        for _ in range(nrep):
            z = tonks_interior(x[0], x[-1], n - 2, h)
            if z is None: z = x[1:-1]  # system violates the cut itself; keep as is
            out.append(np.concatenate([[x[0]], z, [x[-1]]]))
    return out


if __name__ == "__main__":
    lines = []
    for label, df in [("Lissauer2024", lissauer_systems()), ("confirmed transiting", confirmed_transit_systems())]:
        obs = [np.log(g.P.values) for _, g in df.groupby("sys") if len(g) >= 3]
        so = stats_of(obs)
        lines.append(f"\n== {label}: {len(obs)} systems n>=3; observed " + " ".join(f"{k}={v:.3f}" for k, v in so.items()))
        # bootstrap error on observed stats (by system)
        bs = [stats_of([obs[i] for i in rng.integers(0, len(obs), len(obs))]) for _ in range(200)]
        lines.append("   bootstrap sd: " + " ".join(f"{k}={np.std([b[k] for b in bs]):.3f}" for k in so))
        for c in [1.0001, 1.2, 1.3, 1.4, 1.5, 1.6]:
            sn = stats_of(null_systems(obs, c))
            lines.append(f"   exclusion null c={c:.2f}: " + " ".join(f"{k}={v:.3f}" for k, v in sn.items()))
        print("\n".join(lines[-8:]), flush=True)
    (RES / "w14_exclusion_null.txt").write_text("\n".join(lines))
