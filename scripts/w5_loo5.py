"""W5 v5: nested cross-validation. Hyper-parameters (soft-stability centre c, tempering exponent a of the
regularity term) are chosen on the training folds only, then scored on the held-out fold.

Laws:
  U            log-uniform
  EXCL         log-uniform x logistic in ln(period ratio) to both neighbours (no masses); centre nested
  SOFT         log-uniform x logistic in Delta_H (masses from radii); centre nested
  THG, BETA    regularity laws (fold-fitted sigma / beta)
  SOFTxTHG^a   tempered product; c and a nested  (a in 0, .25, .5, .75, 1)
  SOFTxBETA^a  same with BETA
  TB, LND      published-style baselines
Also reports results split by n (4 vs >=5) and by whether the merged gap is the system's widest.
"""
import numpy as np, pandas as pd
from common import *
import w5_loo2 as L2
from w5_loo import law_TB, law_THG, law_BETA, interval_cover

C_GRID = [6, 8, 10, 12, 14]
X_GRID = [1.15, 1.2, 1.3, 1.4, 1.5]
A_GRID = [0, 0.25, 0.5, 0.75, 1.0]


def logistic(d, c, w):
    return 1 / (1 + np.exp(-(d - c) / w))


def cases_for(df):
    out = []
    for s, g in df.groupby("sys"):
        if len(g) < 4: continue
        x_all = np.log(g.P.values); R_all = g.R.values; ms = g.mstar.values[0]
        for j in range(1, len(x_all) - 1):
            x = np.delete(x_all, j); Rn = np.delete(R_all, j); xt = x_all[j]
            grid = np.linspace(x[0] + 1e-4, x[-1] - 1e-4, L2.NG)
            k = np.searchsorted(x, xt)
            Mg = L2.held_mass_guess(Rn[k - 1:k + 1])
            M = mass_from_radius(Rn)
            di, do = L2.hill_both(grid, x, M, Mg, ms)
            kk = np.searchsorted(x, grid)
            lin = grid - x[kk - 1]; lout = x[kk] - grid
            widest = np.argmax(np.diff(x)) == k - 1
            out.append(dict(sys=s, n=len(x_all), j=j, x=x, xt=xt, grid=grid, di=di, do=do, lin=lin, lout=lout,
                            widest=widest, ctx=dict(M=M, Mg=Mg, ms=ms)))
    return out


def lpd(grid, w, xt):
    w = np.maximum(w, 1e-300); w = w / np.trapezoid(w, grid)
    return np.log(max(np.interp(xt, grid, w), 1e-300)), w


def run(df, label, nfold=10):
    cases = cases_for(df)
    systems = {s: g for s, g in df.groupby("sys")}
    test_sys = sorted({c["sys"] for c in cases})
    rng = np.random.default_rng(0); folds = np.array_split(rng.permutation(test_sys), nfold)
    rows = []
    for fi, fold in enumerate(folds):
        fold = set(fold)
        par, _ = L2.fit_par([g for s, g in systems.items() if s not in fold])
        comp = []
        for c in cases:
            x, grid, xt = c["x"], c["grid"], c["xt"]
            d = dict(THG=law_THG(x, grid, par), BETA=law_BETA(x, grid, par), TB=law_TB(x, grid, par),
                     LND=L2.law_LND(x, grid, c["ctx"]))
            for cc in C_GRID:
                d[f"S{cc}"] = logistic(c["di"], cc, 1.5) * logistic(c["do"], cc, 1.5)
            for xx in X_GRID:
                lx = np.log(np.log(xx)) if False else np.log(xx)
                d[f"X{xx}"] = logistic(c["lin"], lx, 0.03) * logistic(c["lout"], lx, 0.03)
            comp.append(d)
        train = [i for i, c in enumerate(cases) if c["sys"] not in fold]
        test = [i for i, c in enumerate(cases) if c["sys"] in fold]

        def mean_lpd(idx, f):
            return np.mean([lpd(cases[i]["grid"], f(comp[i]), cases[i]["xt"])[0] for i in idx])
        cS = max(C_GRID, key=lambda cc: mean_lpd(train, lambda d: d[f"S{cc}"] + 1e-9))
        cX = max(X_GRID, key=lambda xx: mean_lpd(train, lambda d: d[f"X{xx}"] + 1e-9))
        best = {}
        for reg in ["THG", "BETA"]:
            best[reg] = max(((cc, a) for cc in C_GRID for a in A_GRID),
                            key=lambda ca: mean_lpd(train, lambda d: (d[f"S{ca[0]}"] + 1e-9) * np.maximum(d[reg], 1e-300) ** ca[1]))
        print(f"  fold {fi}: sigma={par['sigma']:.2f} beta={par['beta']:.2f} SOFT c={cS} EXCL x={cX} "
              f"SOFTxTHG {best['THG']} SOFTxBETA {best['BETA']}", flush=True)
        for i in test:
            c, d = cases[i], comp[i]
            laws = {"U": np.ones_like(c["grid"]), "EXCL": d[f"X{cX}"] + 1e-9, "SOFT": d[f"S{cS}"] + 1e-9,
                    "THG": d["THG"], "BETA": d["BETA"], "TB": d["TB"], "LND": d["LND"]}
            for reg in ["THG", "BETA"]:
                cc, a = best[reg]
                laws[f"SOFTx{reg}"] = (d[f"S{cc}"] + 1e-9) * np.maximum(d[reg], 1e-300) ** a
            row = dict(sys=c["sys"], n=c["n"], j=c["j"], P=np.exp(c["xt"]), widest=c["widest"], fold=fi)
            for name, w in laws.items():
                l, wn = lpd(c["grid"], w, c["xt"])
                row["lpd_" + name] = l
                c68, c95 = interval_cover(c["grid"], wn, c["xt"]); row["c68_" + name] = c68; row["c95_" + name] = c95
                cdf = np.cumsum(wn) * (c["grid"][1] - c["grid"][0]); row["pit_" + name] = np.interp(c["xt"], c["grid"], cdf)
            rows.append(row)
    r = pd.DataFrame(rows)
    names = [c[4:] for c in r.columns if c.startswith("lpd_")]
    print(f"\n== {label}: {len(r)} held-out planets / {r.sys.nunique()} systems")

    def boot(dl):
        g = dl.groupby(r.sys).sum(); n = len(r)
        return np.std([g.sample(frac=1, replace=True, random_state=i).sum() / n for i in range(500)])
    for nm in names:
        dU = r["lpd_" + nm] - r.lpd_U; dS = r["lpd_" + nm] - r.lpd_SOFT
        print(f"  {nm:10s} vs U {dU.mean():+.3f}+-{boot(dU):.3f}  vs SOFT {dS.mean():+.3f}+-{boot(dS):.3f}  "
              f"cov68 {r['c68_'+nm].mean():.2f} cov95 {r['c95_'+nm].mean():.2f}  "
              f"[n=4: {dU[r.n==4].mean():+.2f}, n>=5: {dU[r.n>=5].mean():+.2f}; widest gap {r.widest.mean():.2f}: "
              f"{dU[r.widest].mean():+.2f} / not {dU[~r.widest].mean():+.2f}]")
    return r


if __name__ == "__main__":
    out = []
    for label, df in [("Lissauer2024", lissauer_systems()), ("confirmed transiting", confirmed_transit_systems())]:
        r = run(df, label); r["sample"] = label; out.append(r)
    pd.concat(out).to_csv(RES / "w5_loo5.csv", index=False)
