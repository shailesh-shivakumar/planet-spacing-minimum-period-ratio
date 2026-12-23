"""W23: what sets the exclusion zone? Compare the lower edge (10th percentile) of adjacent period ratio and of
Delta_H across bins of pair size. Flat PR edge -> exclusion in ln P; flat Delta_H edge -> Hill exclusion."""
import numpy as np, pandas as pd
from common import *
k = lissauer_systems(); pr = adjacent_pairs(k)
pr = pr[(pr.R1 < 6) & (pr.R2 < 6)].copy()
pr["Rp"] = np.sqrt(pr.R1 * pr.R2)
pr["bin"] = pd.qcut(pr.Rp, 5)
g = pr.groupby("bin", observed=True).agg(N=("pr", "size"), PR10=("pr", lambda v: np.percentile(v, 10)),
                                          PR5=("pr", lambda v: np.percentile(v, 5)), PRmed=("pr", "median"),
                                          dH10=("dH", lambda v: np.percentile(v, 10)), dH5=("dH", lambda v: np.percentile(v, 5)),
                                          dHmed=("dH", "median"))
print(g.round(2).to_string())
# bootstrap slope of log edge vs log Rp
rng = np.random.default_rng(0)
def slope(col, q):
    vals = []
    for _ in range(300):
        s = pr.sample(frac=1, replace=True, random_state=int(rng.integers(1e9)))
        e = s.groupby("bin", observed=True)[col].apply(lambda v: np.percentile(v, q))
        x = np.log(s.groupby("bin", observed=True).Rp.median())
        y = np.log(np.log(e)) if col == "pr" else np.log(e)
        vals.append(np.polyfit(x, y, 1)[0])
    return np.mean(vals), np.std(vals)
print("d ln(ln PR10)/d ln R = %.2f +- %.2f   (Hill exclusion predicts +2/3 x 1/... ~ +0.67 for mass~R^1.7..2 -> ~+0.6)" % slope("pr", 10))
print("d ln(dH10)/d ln R    = %.2f +- %.2f   (Hill exclusion predicts 0; lnP exclusion predicts ~ -0.6)" % slope("dH", 10))
