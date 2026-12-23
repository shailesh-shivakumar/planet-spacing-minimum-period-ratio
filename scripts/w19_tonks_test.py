"""W19: Tonks-gas (hard rods) test. If planets are a 1D hard-core gas in ln P with exclusion h = ln c, the free
gaps f_i = d_i - h within a system are iid exponential (grand-canonical limit), so w = f1/(f1+f2) for adjacent gaps
is Uniform(0,1) regardless of the system's scale. Finite-n conditioning on the ends keeps it uniform (Dirichlet(1,...))."""
import numpy as np
from scipy import stats
from common import *
lines = []
for label, df in [("Lissauer2024", lissauer_systems()), ("confirmed transiting", confirmed_transit_systems())]:
    for c in [1.3, 1.4, 1.46, 1.5]:
        h = np.log(c); w = []; viol = 0; tot = 0
        for _, g in df.groupby("sys"):
            if len(g) < 3: continue
            d = np.diff(np.log(g.P.values)); tot += len(d)
            f = d - h; viol += (f <= 0).sum()
            for i in range(len(f) - 1):
                if f[i] > 0 and f[i + 1] > 0: w.append(f[i] / (f[i] + f[i + 1]))
        w = np.array(w)
        ks = stats.kstest(w, "uniform")
        hist = np.histogram(w, bins=5, range=(0, 1))[0]
        lines.append(f"{label} c={c}: N={len(w)} gaps below c: {viol}/{tot}  KS p={ks.pvalue:.3f}  sd(w)={w.std():.3f} (uniform 0.289)  quintiles {hist}")
        print(lines[-1])
(RES / "w19_tonks_test.txt").write_text("\n".join(lines))

# Hill-unit version: free gap f = Delta_H - cH
for label, df in [("Lissauer2024", lissauer_systems()), ("confirmed transiting", confirmed_transit_systems())]:
    for cH in [8, 10, 12, 14]:
        w = []; viol = 0; tot = 0
        for _, g in df.groupby("sys"):
            if len(g) < 3: continue
            P = g.P.values; M = mass_from_radius(g.R.values); ms = g.mstar.values[0]
            dH = mutual_hill(P[:-1], P[1:], M[:-1], M[1:], ms); tot += len(dH)
            f = dH - cH; viol += (f <= 0).sum()
            for i in range(len(f) - 1):
                if f[i] > 0 and f[i + 1] > 0: w.append(f[i] / (f[i] + f[i + 1]))
        w = np.array(w); ks = stats.kstest(w, "uniform")
        lines.append(f"HILL {label} cH={cH}: N={len(w)} below: {viol}/{tot} KS p={ks.pvalue:.3f} sd(w)={w.std():.3f} quintiles {np.histogram(w, bins=5, range=(0, 1))[0]}")
        print(lines[-1])
(RES / "w19_tonks_test.txt").write_text("\n".join(lines))
