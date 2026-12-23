"""W5 v2: LOO predictive benchmark with physical baselines and fold-wise (leave-one-system-out) fitting.

Laws (all conditioned on: exactly one planet missing between the innermost and outermost remaining planets):
  U      log-uniform over the interior span
  STAB   log-uniform over the Hill-stable part (Delta_H >= DMIN to both neighbours; held-out mass = peas guess)
  PRM    DYNAMITE-like period-ratio model: f_PR(P/P_in) * f_PR(P_out/P) with f_PR = KDE of observed adjacent
         period ratios (training systems only), times stability
  LND    Dietrich, Malhotra & Apai 2024 log-normal nearest-neighbour Delta_H (mu=3.14, sigma=0.76) to both
         neighbours
  TB     Titius-Bode insertion (Bovaird & Lineweaver 2013 style)
  THG    thinned hierarchical lognormal gap model (this work), sigma fitted on training systems
  BETA   RMT beta-gas conditional with Atas surmise (this work), beta fitted on training systems
  THGS   THG x stability
"""
import sys, numpy as np, pandas as pd
from scipy import stats, integrate
from common import *
import thg
from rmt import fit_beta
from w5_loo import law_TB, law_THG, law_BETA, interval_cover, norm_density

DMIN = 8.0
NG = 1500


def held_mass_guess(Rn):
    return np.exp(np.mean(np.log(mass_from_radius(Rn))))


def hill_both(grid, x, Mn, Mg, ms):
    """Delta_H from the trial planet (mass Mg) at each grid point to its inner/outer neighbours."""
    P = np.exp(grid); Pv = np.exp(x)
    k = np.searchsorted(x, grid)  # neighbour indices k-1, k
    Pin, Pout = Pv[k - 1], Pv[k]
    Min, Mout = Mn[k - 1], Mn[k]
    return mutual_hill(Pin, P, Min, Mg, ms), mutual_hill(P, Pout, Mg, Mout, ms)


def law_U(x, grid, ctx):
    return np.ones_like(grid) / (x[-1] - x[0])


def law_STAB(x, grid, ctx):
    di, do = hill_both(grid, x, ctx["M"], ctx["Mg"], ctx["ms"])
    w = ((di >= DMIN) & (do >= DMIN)).astype(float)
    return norm_density(grid, w + 1e-6)


def law_PRM(x, grid, ctx):
    kde = ctx["pr_kde"]
    k = np.searchsorted(x, grid)
    lin = grid - x[k - 1]; lout = x[k] - grid
    w = kde(np.log(lin)) / lin * kde(np.log(lout)) / lout  # density in ln(PR) -> PR log-space
    di, do = hill_both(grid, x, ctx["M"], ctx["Mg"], ctx["ms"])
    w = w * ((di >= DMIN) & (do >= DMIN))
    return norm_density(grid, w + 1e-12)


def law_LND(x, grid, ctx):
    di, do = hill_both(grid, x, ctx["M"], ctx["Mg"], ctx["ms"])
    di = np.maximum(di, 1e-3); do = np.maximum(do, 1e-3)
    w = stats.lognorm.pdf(di, 0.76, scale=np.exp(3.14)) * stats.lognorm.pdf(do, 0.76, scale=np.exp(3.14))
    return norm_density(grid, w + 1e-12)


def law_THGS(x, grid, ctx):
    d = law_THG(x, grid, ctx["par"])
    return norm_density(grid, d * (law_STAB(x, grid, ctx) > 1e-3) + 1e-12)


LAWS = dict(U=law_U, STAB=law_STAB, PRM=law_PRM, LND=law_LND, TB=lambda x, g, c: law_TB(x, g, c["par"]),
            THG=lambda x, g, c: law_THG(x, g, c["par"]), BETA=lambda x, g, c: law_BETA(x, g, c["par"]), THGS=law_THGS)


def fit_par(train):
    """train: list of DataFrames (systems)."""
    obs = [np.log(np.diff(np.log(g.P.values))) for g in train if len(g) >= 3]
    sg = np.linspace(0.25, 0.7, 10)
    LL = [thg.total_loglike(obs, s, 1.0) for s in sg]
    sigma = sg[int(np.argmax(LL))]
    r = []
    for g in train:
        if len(g) >= 3:
            d = np.diff(np.log(g.P.values)); r += list(np.minimum(d[:-1], d[1:]) / np.maximum(d[:-1], d[1:]))
    beta, _ = fit_beta(np.array(r))
    Z = integrate.quad(lambda t: (t + t * t) ** beta / (1 + t + t * t) ** (1 + 1.5 * beta), 0, 1)[0]
    lpr = np.concatenate([np.diff(np.log(g.P.values)) for g in train if len(g) >= 2])
    lpr = lpr[lpr < np.log(50)]
    kde_ln = stats.gaussian_kde(np.log(lpr))  # KDE of ln(ln PR)
    pr_kde = lambda lnlnpr: kde_ln(lnlnpr)    # density in ln(ln PR); law_PRM converts
    return dict(sigma=sigma, tab=thg.fn_table(sigma), beta=beta, Z=Z, tb_floor=0.05), pr_kde


def run(df, label, nfold=10):
    systems = {s: g for s, g in df.groupby("sys")}
    keys = sorted(systems)
    test_keys = [s for s in keys if len(systems[s]) >= 4]
    rng = np.random.default_rng(0); folds = np.array_split(rng.permutation(test_keys), nfold)
    rows = []
    for fi, fold in enumerate(folds):
        fold = set(fold)
        par, pr_kde = fit_par([systems[s] for s in keys if s not in fold])
        print(f"  fold {fi}: sigma={par['sigma']:.2f} beta={par['beta']:.2f}", flush=True)
        for s in fold:
            g = systems[s]
            x_all = np.log(g.P.values); R_all = g.R.values; ms = g.mstar.values[0]
            for j in range(1, len(x_all) - 1):
                x = np.delete(x_all, j); Rn = np.delete(R_all, j); xt = x_all[j]
                grid = np.linspace(x[0] + 1e-4, x[-1] - 1e-4, NG)
                grid = grid[~np.isin(np.searchsorted(x, grid), [0, len(x)])]
                ctx = dict(par=par, pr_kde=pr_kde, M=mass_from_radius(Rn), Mg=held_mass_guess(Rn[max(0, np.searchsorted(x, xt) - 1):np.searchsorted(x, xt) + 1]), ms=ms)
                row = dict(sys=s, n=len(x_all), j=j, P=np.exp(xt))
                for name, fn in LAWS.items():
                    d = fn(x, grid, ctx)
                    row["lpd_" + name] = np.log(max(np.interp(xt, grid, d), 1e-300))
                    c68, c95 = interval_cover(grid, d, xt); row["c68_" + name] = c68; row["c95_" + name] = c95
                    # PIT value
                    cdf = np.cumsum(d) * (grid[1] - grid[0]); row["pit_" + name] = np.interp(xt, grid, cdf)
                rows.append(row)
    r = pd.DataFrame(rows)
    print(f"\n== {label}: {len(r)} held-out planets from {r.sys.nunique()} systems")
    for name in LAWS:
        dl = r["lpd_" + name] - r.lpd_U
        # system-level bootstrap se
        bs = [dl.groupby(r.sys).sum().sample(frac=1, replace=True, random_state=i).sum() / len(r) for i in range(300)]
        print(f"  {name:5s} lpd-U {dl.mean():+.3f} (boot se {np.std(bs):.3f})  cov68 {r['c68_'+name].mean():.2f}  cov95 {r['c95_'+name].mean():.2f}")
    return r


if __name__ == "__main__":
    out = []
    samples = [("DR25 non-FP", kepler_dr25_systems()), ("confirmed transiting", confirmed_transit_systems())]
    if (DATA / "lissauer2024.csv").exists():
        from common import lissauer_systems
        samples.append(("Lissauer2024", lissauer_systems()))
    for label, df in samples:
        r = run(df, label); r["sample"] = label; out.append(r)
    pd.concat(out).to_csv(RES / "w5_loo2.csv", index=False)
