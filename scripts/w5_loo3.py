"""W5 v3: add combined and resonance-aware laws to the fold-wise LOO benchmark.

  THGxLND  product of THG (scale-free ratio regularity) and LND (Dietrich+2024 Hill-spacing lognormal)
  BETAxLND product of BETA and LND
  RES(f)   (1-f) THGxLND + f * resonant-completion component: new planet sits 0-3% wide of a first-order
           (2:1, 3:2, 4:3, 5:4) or 5:3 resonance with its inner or outer neighbour, weighted by THG gap weights
  SOFTSTAB log-uniform x logistic stability weight (Delta_H scale 1.5 around 8) -- fair version of STAB
Paired system-bootstrap errors of differences vs THG are reported.
"""
import numpy as np, pandas as pd
from scipy import stats
from common import *
import w5_loo2 as L2
from w5_loo import norm_density

RESN = [2.0, 1.5, 4 / 3, 1.25, 5 / 3]


def soft_stab(x, grid, ctx):
    di, do = L2.hill_both(grid, x, ctx["M"], ctx["Mg"], ctx["ms"])
    s = lambda d: 1 / (1 + np.exp(-(d - 8) / 1.5))
    return s(di) * s(do)


def law_SOFTSTAB(x, grid, ctx):
    return norm_density(grid, soft_stab(x, grid, ctx) + 1e-12)


def law_THGxLND(x, grid, ctx):
    return norm_density(grid, L2.LAWS["THG"](x, grid, ctx) * L2.law_LND(x, grid, ctx) + 1e-300)


def law_BETAxLND(x, grid, ctx):
    return norm_density(grid, L2.LAWS["BETA"](x, grid, ctx) * L2.law_LND(x, grid, ctx) + 1e-300)


def res_component(x, grid, ctx):
    k = np.searchsorted(x, grid)
    lin = grid - x[k - 1]; lout = x[k] - grid
    w = np.zeros_like(grid)
    for p in RESN:
        lp = np.log(p)
        for l in (lin, lout):
            off = l - lp  # ln(PR) - ln(res)
            w += ((off > 0) & (off < 0.03)) / 0.03
    base = L2.LAWS["THG"](x, grid, ctx)
    # gap weights from THG: integrate THG density over each gap
    gw = np.array([base[k == i].sum() for i in range(1, len(x))]); gw = gw / gw.sum()
    out = np.zeros_like(grid)
    for i in range(1, len(x)):
        m = k == i
        if w[m].sum() > 0:
            out[m] = gw[i - 1] * w[m] / (w[m].sum() * (grid[1] - grid[0]))
    return out


def make_res(f):
    def law(x, grid, ctx):
        a = law_THGxLND(x, grid, ctx); b = res_component(x, grid, ctx)
        if b.sum() == 0: return a
        return norm_density(grid, (1 - f) * a + f * b)
    return law


L2.LAWS.update({"SOFTSTAB": law_SOFTSTAB, "THGxLND": law_THGxLND, "BETAxLND": law_BETAxLND,
                "RES05": make_res(0.05), "RES10": make_res(0.10), "RES20": make_res(0.20)})

if __name__ == "__main__":
    out = []
    for label, df in [("Lissauer2024", lissauer_systems()), ("confirmed transiting", confirmed_transit_systems()),
                      ("DR25 non-FP", kepler_dr25_systems())]:
        r = L2.run(df, label); r["sample"] = label; out.append(r)
        d = r
        for name in ["LND", "BETA", "THGxLND", "BETAxLND", "RES05", "RES10", "RES20"]:
            dl = d["lpd_" + name] - d.lpd_THG
            g = dl.groupby(d.sys).sum(); n = len(d)
            bs = [g.sample(frac=1, replace=True, random_state=i).sum() / n for i in range(500)]
            print(f"    {name} - THG = {dl.mean():+.3f} +- {np.std(bs):.3f}")
    pd.concat(out).to_csv(RES / "w5_loo3.csv", index=False)
