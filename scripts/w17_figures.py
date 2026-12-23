"""W17: draft paper figures -> results/fig_*.png"""
import numpy as np, pandas as pd, re
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
from w14_exclusion_null import stats_of, null_systems

df = lissauer_systems()
obs = [np.log(g.P.values) for _, g in df.groupby("sys") if len(g) >= 3]

# Fig 1: middle-planet fractional position u and gap ratio r, observed vs exclusion null and no-exclusion null
def u_and_r(systems):
    u, r = [], []
    for x in systems:
        d = np.diff(x)
        r += list(np.minimum(d[:-1], d[1:]) / np.maximum(d[:-1], d[1:]))
        for j in range(1, len(x) - 1): u.append((x[j] - x[j - 1]) / (x[j + 1] - x[j - 1]))
    return np.array(u), np.array(r)
uo, ro = u_and_r(obs)
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for c, lab, st in [(1.0001, "no exclusion", ":"), (1.46, "exclusion c=1.46", "-")]:
    un, rn = u_and_r(null_systems(obs, c, nrep=100))
    ax[0].hist(un, bins=20, range=(0, 1), density=True, histtype="step", ls=st, lw=2, label=lab)
    ax[1].hist(rn, bins=20, range=(0, 1), density=True, histtype="step", ls=st, lw=2, label=lab)
ax[0].hist(uo, bins=20, range=(0, 1), density=True, alpha=0.4, color="k", label="Kepler (Lissauer+2024)")
ax[1].hist(ro, bins=20, range=(0, 1), density=True, alpha=0.4, color="k", label="Kepler")
ax[0].set_xlabel("fractional log-period position of middle planet u"); ax[1].set_xlabel("consecutive gap ratio r")
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
# panel 3: statistics vs c
txt = (RES / "w14b_exclusion_null.txt").read_text().splitlines()
cs, vals = [], {k: [] for k in ["r", "rho", "C", "sd_u"]}
for l in txt:
    m = re.match(r"lnP c=([\d.]+): r=([\d.]+) rho=([-\d.]+) C=([\d.]+) sd_u=([\d.]+)", l)
    if m:
        cs.append(float(m.group(1)))
        for k, g in zip(vals, m.groups()[1:]): vals[k].append(float(g))
obsl = txt[0]
ob = {k: float(re.search(k + r"=([-\d.]+)\+-([\d.]+)", obsl).group(1)) for k in vals}
os_ = {k: float(re.search(k + r"=[-\d.]+\+-([\d.]+)", obsl).group(1)) for k in vals}
for k, col in zip(vals, ["C0", "C1", "C2", "C3"]):
    y = (np.array(vals[k]) - ob[k]) / os_[k]
    ax[2].plot(cs, y, "o-", color=col, label=k)
ax[2].axhspan(-1, 1, color="grey", alpha=0.2); ax[2].axhline(0, color="k", lw=0.5)
ax[2].set_xlabel("exclusion period ratio c"); ax[2].set_ylabel("(null - observed) / sigma_obs"); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(RES / "fig_exclusion_null.png", dpi=130)

# Fig 2: LOO nested-CV scores
r = pd.read_csv(RES / "w5_loo5.csv")
fig, ax = plt.subplots(figsize=(7, 4))
names = ["TB", "LND", "BETA", "THG", "SOFT", "EXCL"]
for k, (smp, off) in enumerate([("Lissauer2024", -0.15), ("confirmed transiting", 0.15)]):
    s = r[r["sample"] == smp]
    m = [np.mean(s["lpd_" + n] - s.lpd_U) for n in names]
    g = {n: (s["lpd_" + n] - s.lpd_U).groupby(s.sys).sum() for n in names}
    e = [np.std([g[n].sample(frac=1, replace=True, random_state=i).sum() / len(s) for i in range(300)]) for n in names]
    ax.errorbar(np.arange(len(names)) + off, m, e, fmt="o", label=smp)
ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
ax.set_ylabel("mean log predictive density gain vs log-uniform (nats)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(RES / "fig_loo_scores.png", dpi=130)
print("figures written")
