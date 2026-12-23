"""W2: reproduce Fabrycky 2014 period-ratio features and Weiss 2018 peas-in-a-pod correlations;
first look at RMT gap-ratio statistic <r>."""
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *

out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

for label, df in [("DR25 candidates (non-FP)", kepler_dr25_systems()),
                  ("DR25 score>0.9", kepler_dr25_systems(min_score=0.9)),
                  ("Confirmed transiting (pscomppars)", confirmed_transit_systems())]:
    say(f"\n== {label}")
    nsys = df.groupby("sys").size()
    say("systems by multiplicity:", nsys.value_counts().sort_index().to_dict())
    pr = adjacent_pairs(df)
    pr = pr[pr.pr < 50]
    say("adjacent pairs:", len(pr), " median P ratio %.3f" % pr.pr.median(),
        " median Delta_H %.1f" % pr.dH.median(), " frac Delta_H<10: %.3f" % (pr.dH < 10).mean())
    # Fabrycky features: excess just wide of 3:2 and 2:1, deficit just inside
    for res in [1.5, 2.0]:
        z = (pr.pr - res) / res
        wide = ((z > 0) & (z < 0.03)).sum(); narrow = ((z < 0) & (z > -0.03)).sum()
        say(f"  near {res}: wide(0..+3%)={wide} inside(-3%..0)={narrow}")
    # Weiss 2018: adjacent size correlation and spacing correlation
    a = pr.sort_values(["sys", "i"])
    rr = []
    for s, g in a.groupby("sys"):
        g = g.sort_values("i")
        for j in range(len(g) - 1):
            rr.append((g.pr.values[j], g.pr.values[j + 1]))
    rr = np.array(rr)
    if len(rr) > 5:
        say("  spacing corr (P_{j+1}/P_j vs P_{j+2}/P_{j+1}): Pearson(log) %.3f, Spearman %.3f, N=%d" %
            (stats.pearsonr(np.log(rr[:, 0]), np.log(rr[:, 1]))[0], stats.spearmanr(rr[:, 0], rr[:, 1])[0], len(rr)))
    m = (pr.R1 < 30) & (pr.R2 < 30)
    say("  size corr (log R1 vs log R2): Pearson %.3f N=%d" % (stats.pearsonr(np.log(pr.R1[m]), np.log(pr.R2[m]))[0], m.sum()))
    g = gap_ratios(df)
    for n in sorted(g.n.unique()):
        gg = g[g.n == n]
        say(f"  gap-ratio <r> for n={n}: {gg.r.mean():.3f} +- {gg.r.std()/np.sqrt(len(gg)):.3f} (N={len(gg)})")
    say(f"  gap-ratio <r> all n>=3: {g.r.mean():.3f}  [Poisson 0.386, GOE 0.531, GUE 0.600, uniform 1]")
    if label.startswith("DR25 candidates"):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].hist(pr.pr[pr.pr < 4], bins=np.linspace(1, 4, 151)); ax[0].set_xlabel("P_out/P_in")
        for res in [4/3, 1.5, 5/3, 2, 2.5, 3]: ax[0].axvline(res, color="r", lw=0.5)
        rgrid = np.linspace(0, 1, 201)
        ax[1].hist(g.r, bins=25, density=True, histtype="step", label="Kepler DR25")
        for b, lab in [(0, "Poisson"), (1, "GOE"), (2, "GUE"), (4, "GSE")]:
            Z = {0: 2/3, 1: 8/27, 2: 4*np.pi/(81*np.sqrt(3)), 4: 4*np.pi/(729*np.sqrt(3))}[b]
            # Atas et al. 2013 surmise for r in [0,1] is 2x the r~ density on [0,inf) restricted
            pdf = 2 * (rgrid + rgrid**2)**b / (1 + rgrid + rgrid**2)**(1 + 1.5*b) / Z
            ax[1].plot(rgrid, pdf, label=lab)
        ax[1].legend(); ax[1].set_xlabel("r = min/max adjacent log-P gaps")
        fig.tight_layout(); fig.savefig(RES / "w2_period_ratio_and_r.png", dpi=120)

(RES / "w2_reproduce.txt").write_text("\n".join(out))
