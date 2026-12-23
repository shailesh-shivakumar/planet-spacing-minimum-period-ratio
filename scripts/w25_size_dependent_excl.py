"""W25: does a size-dependent exclusion edge (ln c proportional to R_pair^0.49, normalised to c=1.46 at R=1.8 Re; W23
slope) predict better than a constant edge? LOO on Lissauer 2024 and non-Kepler confirmed (held-out radius guessed
as the geometric mean of its two neighbours)."""
import numpy as np, pandas as pd
from common import *
from w5_loo import interval_cover

def dens(x, R, grid, mode, w=0.03):
    k = np.searchsorted(x, grid); lin = grid - x[k - 1]; lout = x[k] - grid
    Rg = np.sqrt(R[k - 1] * R[k])  # guess for the missing planet
    if mode == "const":
        hin = hout = np.log(1.46) * np.ones_like(grid)
    else:
        hin = np.log(1.46) * (np.sqrt(R[k - 1] * Rg) / 1.8) ** 0.49
        hout = np.log(1.46) * (np.sqrt(R[k] * Rg) / 1.8) ** 0.49
    s = lambda d, h: 1 / (1 + np.exp(-(d - h) / w))
    v = s(lin, hin) * s(lout, hout) + 1e-9
    return v / np.trapezoid(v, grid)

def run(df, label):
    rows = []
    for sname, g in df.groupby("sys"):
        if len(g) < 4: continue
        x_all = np.log(g.P.values); R_all = np.clip(g.R.values, 0.3, 20)
        for j in range(1, len(x_all) - 1):
            x = np.delete(x_all, j); R = np.delete(R_all, j); xt = x_all[j]
            grid = np.linspace(x[0] + 1e-4, x[-1] - 1e-4, 2000)
            row = dict(sys=sname)
            for m in ["const", "size"]:
                d = dens(x, R, grid, m); row[m] = np.log(max(np.interp(xt, grid, d), 1e-300))
            rows.append(row)
    r = pd.DataFrame(rows); dl = r["size"] - r["const"]; g = dl.groupby(r.sys).sum()
    se = np.std([g.sample(frac=1, replace=True, random_state=i).sum() / len(r) for i in range(500)])
    print(f"{label}: N={len(r)}  size-dependent minus constant edge: {dl.mean():+.3f} +- {se:.3f} nats")

run(lissauer_systems(), "Lissauer2024")
p = pd.read_csv(DATA / "pscomppars.csv").dropna(subset=["pl_orbper", "pl_rade"])
p = p[~p.hostname.str.startswith(("Kepler", "KOI"))].rename(columns={"hostname": "sys", "pl_orbper": "P", "pl_rade": "R"}).sort_values(["sys", "P"])
run(p, "non-Kepler confirmed (with radii)")
