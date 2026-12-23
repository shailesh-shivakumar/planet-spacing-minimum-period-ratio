"""W14c: does the exclusion null reproduce the Jiang, Xie & Zhou 2020 spacing 'dichotomy'
(adjacent period ratios correlated only in tightly packed systems, mean PR < ~1.6)?"""
import numpy as np
from scipy import stats
from common import *
from w14_exclusion_null import null_systems, rng
df = lissauer_systems()
obs = [np.log(g.P.values) for _, g in df.groupby("sys") if len(g) >= 3]
def rho_split(systems, cut):
    out = {}
    for lab, sel in [("tight", lambda x: np.exp(np.mean(np.diff(x))) < cut), ("loose", lambda x: np.exp(np.mean(np.diff(x))) >= cut)]:
        a, b = [], []
        for x in systems:
            if not sel(x): continue
            d = np.diff(x)
            for i in range(len(d) - 1): a.append(d[i]); b.append(d[i + 1])
        out[lab] = (stats.spearmanr(a, b)[0], len(a))
    return out
lines = []
for cut in [1.6, 1.7, 2.0]:
    o = rho_split(obs, cut); n = rho_split(null_systems(obs, 1.46, nrep=100), cut)
    bs = [rho_split([obs[i] for i in rng.integers(0, len(obs), len(obs))], cut) for _ in range(200)]
    sd = {k: np.std([b[k][0] for b in bs]) for k in o}
    lines.append(f"mean PR cut {cut}: " + "  ".join(f"{k}: obs rho {o[k][0]:+.3f}+-{sd[k]:.3f} (N={o[k][1]}) null {n[k][0]:+.3f}" for k in o))
    print(lines[-1], flush=True)
(RES / "w14c_dichotomy.txt").write_text("\n".join(lines))
