"""W5 v4: is spacing regularity predictive beyond soft Hill stability?
SOFTc: log-uniform x logistic(Delta_H; centre c, width w) to both neighbours.
THGxSOFT, BETAxSOFT, THGxLND: combinations. Report paired differences vs SOFT8."""
import numpy as np, pandas as pd
from common import *
import w5_loo2 as L2
from w5_loo import norm_density


def soft(c, w=1.5):
    def f(x, grid, ctx):
        di, do = L2.hill_both(grid, x, ctx["M"], ctx["Mg"], ctx["ms"])
        s = lambda d: 1 / (1 + np.exp(-(d - c) / w))
        return s(di) * s(do)
    return f


def law_soft(c, w=1.5):
    s = soft(c, w)
    return lambda x, g, ctx: norm_density(g, s(x, g, ctx) + 1e-12)


def combo(base, c=8, w=1.5):
    s = soft(c, w)
    return lambda x, g, ctx: norm_density(g, L2.LAWS[base](x, g, ctx) * s(x, g, ctx) + 1e-300)


def thg_lnd(x, g, ctx):
    return norm_density(g, L2.LAWS["THG"](x, g, ctx) * L2.law_LND(x, g, ctx) + 1e-300)


base_laws = {k: L2.LAWS[k] for k in ["U", "LND", "TB", "THG", "BETA"]}
L2.LAWS.clear(); L2.LAWS.update(base_laws)
L2.LAWS.update({"SOFT6": law_soft(6), "SOFT8": law_soft(8), "SOFT10": law_soft(10), "SOFT12": law_soft(12),
                "SOFT8w3": law_soft(8, 3), "THGxLND": thg_lnd})
L2.LAWS.update({"THGxSOFT8": combo("THG"), "BETAxSOFT8": combo("BETA"), "THGxSOFT10": combo("THG", 10)})

if __name__ == "__main__":
    out = []
    for label, df in [("Lissauer2024", lissauer_systems()), ("confirmed transiting", confirmed_transit_systems())]:
        r = L2.run(df, label); r["sample"] = label; out.append(r)
        for name in L2.LAWS:
            if name == "SOFT8": continue
            dl = r["lpd_" + name] - r.lpd_SOFT8
            g = dl.groupby(r.sys).sum(); n = len(r)
            bs = [g.sample(frac=1, replace=True, random_state=i).sum() / n for i in range(500)]
            print(f"    {name} - SOFT8 = {dl.mean():+.3f} +- {np.std(bs):.3f}")
    pd.concat(out).to_csv(RES / "w5_loo4.csv", index=False)
