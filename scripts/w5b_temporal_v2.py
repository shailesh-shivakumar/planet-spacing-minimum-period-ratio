"""W5b: retrodiction test. For planets discovered after >=2 earlier planets in the same system and lying
between them, score each law's predictive density at the true log P given only the earlier planets.
Caveat: disc_year for Kepler planets is the validation year (the KOI may have been known earlier), so
the cleanest cases are flagged 'clean' (found by a later, independent search or method)."""
import numpy as np, pandas as pd
from common import *
from w5_loo import law_U, law_TB, law_THG, law_BETA, fit_params, interior_grid, interval_cover
from w24_transfer import soft

CLEAN = {"Kepler-90 i", "TOI-700 e", "LP 791-18 d", "AU Mic d", "HIP 41378 g", "Kepler-20 g", "HD 3167 d",
         "Kepler-139 f", "pi Men d", "HD 164922 e", "GJ 433 d", "HD 190360 d", "GJ 3293 d", "TOI-1233.01",
         "55 Cnc c", "55 Cnc f", "HD 160691 e"}

if __name__ == "__main__":
    par = fit_params(confirmed_transit_systems())
    laws = dict(U=law_U, TB=law_TB, THG=law_THG, BETA=law_BETA, EXCL=lambda x, g, p: soft(x, g, 1.40, 0.03))
    p = pd.read_csv(DATA / "pscomppars.csv")
    rows = []
    for h, g in p.groupby("hostname"):
        g = g.dropna(subset=["pl_orbper"]).sort_values("pl_orbper")
        if len(g) < 3: continue
        for _, r in g[g.disc_year > g.disc_year.min()].iterrows():
            e = g[g.disc_year < r.disc_year]
            if len(e) < 2: continue
            x = np.log(e.pl_orbper.values); xt = np.log(r.pl_orbper)
            if not (x[0] < xt < x[-1]): continue
            grid = interior_grid(x)
            row = dict(host=h, planet=r.pl_name, P=r.pl_orbper, year=r.disc_year, method=r.discoverymethod,
                       n_before=len(x), clean=r.pl_name in CLEAN)
            for name, fn in laws.items():
                d = fn(x, grid, par)
                row["lpd_" + name] = np.log(np.interp(xt, grid, d))
                row["c68_" + name] = interval_cover(grid, d, xt)[0]
                row["mode_" + name] = np.exp(grid[np.argmax(d)])
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(RES / "w5b_temporal_v2.csv", index=False)
    pd.set_option("display.width", 250)
    print(d[["planet", "P", "year", "method", "n_before", "clean", "mode_THG", "lpd_U", "lpd_TB", "lpd_THG", "lpd_BETA", "lpd_EXCL"]].round(2).to_string())
    for sub, lab in [(d, "all"), (d[d.clean], "clean")]:
        print(f"\n{lab}: N={len(sub)}", " ".join(f"{n}: {sub['lpd_'+n].mean()-sub.lpd_U.mean():+.2f} (cov68 {sub['c68_'+n].mean():.2f})" for n in laws))
