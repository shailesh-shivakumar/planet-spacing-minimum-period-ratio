"""W3 first look: effective Dyson index beta from the gap-ratio distribution (Atas et al. 2013 surmise),
and simple nulls (iid log-uniform, hard-core Tonks gas in log P / Hill units)."""
import numpy as np, pandas as pd
from scipy import optimize, integrate, stats
from common import *

def atas_pdf(r, b):
    """Atas 2013 surmise for r in [0,1] (folded): P(r)=2/Z_b (r+r^2)^b/(1+r+r^2)^(1+3b/2)."""
    f = lambda x: (x + x * x) ** b / (1 + x + x * x) ** (1 + 1.5 * b)
    Z = integrate.quad(f, 0, 1)[0]
    return f(r) / Z

def fit_beta(r):
    nll = lambda b: -np.sum(np.log(atas_pdf(r, b)))
    res = optimize.minimize_scalar(nll, bounds=(0, 15), method="bounded")
    b = res.x
    # curvature error
    h = 0.05; c = (nll(b + h) - 2 * nll(b) + nll(b - h)) / h**2
    return b, 1 / np.sqrt(c) if c > 0 else np.nan

def r_of_gaps(d):
    return np.minimum(d[:-1], d[1:]) / np.maximum(d[:-1], d[1:])

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    k = kepler_dr25_systems()
    g = gap_ratios(k)
    b, e = fit_beta(g.r.values)
    print(f"DR25 log-P gap ratios: N={len(g)} <r>={g.r.mean():.3f} beta_eff={b:.2f}+-{e:.2f}")
    for n in [3, 4, 5]:
        gg = g[g.n == n] if n < 5 else g[g.n >= 5]
        bb, ee = fit_beta(gg.r.values); print(f"  n={n}{'+' if n==5 else ''}: beta={bb:.2f}+-{ee:.2f} N={len(gg)}")
    # KS test against fitted surmise
    cdf = lambda x: integrate.quad(lambda t: atas_pdf(t, b), 0, x)[0]
    print("  KS vs fitted surmise p=%.3f" % stats.kstest(g.r.values, np.vectorize(cdf)).pvalue)

    # Hill-unit gap ratios
    rows = []
    for s, gg in k.groupby("sys"):
        if len(gg) < 3: continue
        P = gg.P.values; M = mass_from_radius(gg.R.values); ms = gg.mstar.values[0]
        dH = np.array([mutual_hill(P[i], P[i+1], M[i], M[i+1], ms) for i in range(len(P)-1)])
        rows += list(r_of_gaps(dH))
    rH = np.array(rows)
    b2, e2 = fit_beta(rH)
    print(f"DR25 Hill-unit gap ratios: <r>={rH.mean():.3f} beta_eff={b2:.2f}+-{e2:.2f}")

    # Null 1: Tonks gas in log P: n points log-uniform in window with min period ratio pmin
    def tonks(n, lo, hi, pmin, nsim=20000):
        out = []
        L = np.log(hi / lo); h = np.log(pmin)
        for _ in range(nsim):
            # hard rods: sample free length then add rods
            free = L - (n - 1) * h
            if free <= 0: return np.array([])
            u = np.sort(rng.uniform(0, free, n)) + h * np.arange(n)
            out += list(r_of_gaps(np.diff(u)))
        return np.array(out)

    for pmin in [1.2, 1.3, 1.4]:
        t = tonks(3, 0.5, 400, pmin)
        print(f"Tonks n=3 window 0.5-400 d, Pmin={pmin}: <r>={t.mean():.3f}")
    # Null 2: Tonks conditioned to empirical extent: shuffle-free surrogate: keep each system's inner/outer
    # planet and pmin=1.2, redistribute interior planets uniformly with hard core
    rs = []
    for s, gg in k.groupby("sys"):
        n = len(gg)
        if n < 3: continue
        x = np.log(gg.P.values); L = x[-1] - x[0]; h = np.log(1.2)
        for _ in range(200):
            free = L - (n - 1) * h
            if free <= 0: continue
            u = np.sort(rng.uniform(0, free, n - 2))
            pts = np.concatenate([[0], u + h * np.arange(1, n - 1), [L]])
            rs += list(r_of_gaps(np.diff(pts)))
    rs = np.array(rs)
    print(f"Surrogate (fixed ends, hard core 1.2): <r>={rs.mean():.3f}  vs observed {g.r.mean():.3f}")
