"""W5: leave-one-planet-out (LOO) predictive benchmark of spacing laws.

For every system with n>=4 observed planets, hold out each interior planet j in turn. Given the remaining
n-1 planets and the knowledge that exactly one planet is missing between the innermost and outermost
remaining planets, each law gives a predictive density over x = log P of the missing planet.
Score = log predictive density at the true x (proper scoring rule), plus 68%/95% interval coverage.

Laws:
  U    uniform in log P over the interior span (baseline)
  GAP  widest-gap midpoint: missing planet in the widest log-P gap, Gaussian around the midpoint with
       width fitted (tests the naive rule)
  TB   Titius-Bode / geometric law (Bovaird & Lineweaver 2013 style): insert one planet so that
       log P_n = a + b*n fits best; predictive = mixture over insertion slots weighted by fit likelihood
  THG  thinned hierarchical lognormal gap model (thg.py): P(gap i) from k=1 vs k=0 likelihoods,
       split density from predict_split
  BETA RMT beta-gas conditional: weight insertion position u by prod P_beta(r) of the new gap-ratio
       sequence (Atas surmise), beta fitted on the training data
"""
import sys, numpy as np, pandas as pd
from scipy import stats, integrate
from common import *
import thg

XGRID_N = 2000


def interior_grid(x):
    return np.linspace(x[0] + 1e-4, x[-1] - 1e-4, XGRID_N)


def norm_density(grid, w):
    w = np.maximum(w, 1e-300)
    return w / np.trapezoid(w, grid)


def law_U(x, grid, par):
    return np.ones_like(grid) / (x[-1] - x[0])


def law_GAP(x, grid, par):
    d = np.diff(x); i = np.argmax(d)
    mid = 0.5 * (x[i] + x[i + 1]); s = par["gap_w"] * d[i]
    return norm_density(grid, stats.norm.pdf(grid, mid, s) * ((grid > x[i]) & (grid < x[i + 1])) + 1e-12)


def law_TB(x, grid, par):
    """Mixture over insertion slots k (between x[k], x[k+1]); in each slot fit line to n points with the
    missing index; predictive Gaussian at the fitted position with residual scatter."""
    n = len(x); dens = np.zeros_like(grid); wts = []
    comps = []
    for k in range(n - 1):
        idx = np.concatenate([np.arange(k + 1), np.arange(k + 2, n + 1)])
        A = np.vstack([np.ones(n), idx]).T
        coef, res, *_ = np.linalg.lstsq(A, x, rcond=None)
        resid = x - A @ coef
        s2 = max((resid ** 2).sum() / max(n - 2, 1), 1e-4)
        ll = stats.norm.logpdf(resid, 0, np.sqrt(s2)).sum()
        mu = coef[0] + coef[1] * (k + 1)
        comps.append((mu, np.sqrt(s2 + par["tb_floor"] ** 2), ll, k))
    lls = np.array([c[2] for c in comps]); w = np.exp(lls - lls.max()); w /= w.sum()
    for (mu, s, _, k), wk in zip(comps, w):
        inside = (grid > x[k]) & (grid < x[k + 1])
        g = stats.norm.pdf(grid, mu, s) * inside
        if g.sum() > 0:
            dens += wk * g / np.trapezoid(g, grid)
    return norm_density(grid, dens + 1e-12)


def law_THG(x, grid, par):
    sigma = par["sigma"]; tab = par["tab"]
    L = np.log(np.diff(x))
    # exactly one missing planet: weights per gap from k=1 vs k=0 components given scale posterior
    x2 = L[None, :] - thg.MG[:, None]
    f0 = np.interp(x2, thg.XG, tab[0], left=1e-300, right=1e-300)
    f1 = np.interp(x2, thg.XG, tab[1], left=1e-300, right=1e-300)
    dens = np.zeros_like(grid)
    lf0 = np.log(f0)
    tot = lf0.sum(1)
    gw = []
    for i in range(len(L)):
        lw = tot - lf0[:, i] + np.log(f1[:, i])  # over m
        gw.append(lw)
    gw = np.array(gw)  # (gaps, M)
    mx = gw.max()
    W = np.exp(gw - mx)  # joint weight of (gap i, m)
    Z = W.sum()
    for i in range(len(L)):
        wi = W[i].sum() / Z
        if wi < 1e-8: continue
        mw = W[i] / W[i].sum()
        G = x[i + 1] - x[i]
        u, lik = thg.predict_split(G, sigma, mw)
        inside = (grid > x[i]) & (grid < x[i + 1])
        dens[inside] += wi * np.interp(grid[inside] - x[i], u, lik)
    return norm_density(grid, dens + 1e-12)


def atas_logpdf(r, b, Z):
    return b * np.log(r + r * r) - (1 + 1.5 * b) * np.log(1 + r + r * r) - np.log(Z)


def law_BETA(x, grid, par):
    b = par["beta"]; Z = par["Z"]
    dens = np.zeros_like(grid)
    for j, xg in enumerate(grid):
        y = np.sort(np.append(x, xg)); d = np.diff(y)
        r = np.minimum(d[:-1], d[1:]) / np.maximum(d[:-1], d[1:])
        dens[j] = np.exp(atas_logpdf(np.maximum(r, 1e-12), b, Z).sum())
    return norm_density(grid, dens + 1e-300)


def interval_cover(grid, dens, xt, levels=(0.68, 0.95)):
    """HPD coverage: is xt inside the HPD region of given mass?"""
    dx = np.gradient(grid); order = np.argsort(-dens); c = np.cumsum(dens[order] * dx[order])
    dt = np.interp(xt, grid, dens)
    out = []
    for lv in levels:
        thr = dens[order][np.searchsorted(c, lv)]
        out.append(dt >= thr)
    return out


def run(df, label, par, laws):
    rows = []
    for s, g in df.groupby("sys"):
        if len(g) < 4: continue
        x_all = np.log(g.P.values)
        for j in range(1, len(x_all) - 1):
            x = np.delete(x_all, j); xt = x_all[j]
            grid = interior_grid(x)
            row = dict(sys=s, n=len(x_all), j=j, P=np.exp(xt))
            for name, fn in laws.items():
                dens = fn(x, grid, par)
                row[f"lpd_{name}"] = np.log(np.interp(xt, grid, dens))
                c68, c95 = interval_cover(grid, dens, xt)
                row[f"c68_{name}"] = c68; row[f"c95_{name}"] = c95
                # point prediction = mode
                row[f"err_{name}"] = grid[np.argmax(dens)] - xt
            rows.append(row)
    r = pd.DataFrame(rows)
    print(f"\n== {label}: {len(r)} held-out planets from {r.sys.nunique()} systems")
    for name in laws:
        print(f"  {name:5s} mean lpd {r[f'lpd_{name}'].mean():+.3f}  (vs U {r[f'lpd_{name}'].mean()-r['lpd_U'].mean():+.3f}, "
              f"se {np.std(r[f'lpd_{name}']-r['lpd_U'])/np.sqrt(len(r)):.3f})  cov68 {r[f'c68_{name}'].mean():.2f} "
              f"cov95 {r[f'c95_{name}'].mean():.2f}  median|err| in lnP {np.median(np.abs(r[f'err_{name}'])):.3f}")
    return r


def fit_params(df):
    from w4_thg_fit import systems_from
    from rmt import fit_beta
    obs, _ = systems_from(df)
    sg, qg, LL = thg.fit(obs, s_grid=np.linspace(0.2, 0.7, 11), q_grid=np.array([1.0]))
    sigma = sg[np.argmax(LL[:, 0])]
    g = gap_ratios(df); beta, _ = fit_beta(g.r.values)
    Z = integrate.quad(lambda t: (t + t * t) ** beta / (1 + t + t * t) ** (1 + 1.5 * beta), 0, 1)[0]
    return dict(sigma=sigma, tab=thg.fn_table(sigma), beta=beta, Z=Z, gap_w=0.2, tb_floor=0.05)


if __name__ == "__main__":
    laws = dict(U=law_U, GAP=law_GAP, TB=law_TB, THG=law_THG, BETA=law_BETA)
    out = []
    for label, df in [("DR25 non-FP", kepler_dr25_systems()), ("confirmed transiting", confirmed_transit_systems())]:
        par = fit_params(df)
        print(label, "params: sigma=%.2f beta=%.2f" % (par["sigma"], par["beta"]))
        r = run(df, label, par, laws); r["sample"] = label; out.append(r)
    pd.concat(out).to_csv(RES / "w5_loo.csv", index=False)
