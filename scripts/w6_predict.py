"""W6: prediction list of missing planets in gaps of known multis (Kepler DR25 + TESS TOIs).

For each adjacent pair (gap) of each system:
  BF      = p(L | one planet missing in this gap) / p(L | none), THG model, system scale m marginalised over
            the population distribution N(mu_m, tau) fitted from n>=3 systems (so n=2 systems get a BF too).
            BF does not depend on the unidentified detection fraction q.
  window  = 68% and 95% HPD of the missing planet's period (THG split posterior).
  R_pred  = geometric mean of neighbour radii (peas in a pod), SNR_pred if it transits (scaled from neighbours).
  dH      = mutual Hill spacings to both neighbours at the mode; SPOCK stability probability (optional).
"""
import sys, numpy as np, pandas as pd
from scipy import stats
from common import *
import thg

SIGMA = 0.45


def pop_scale(dfs):
    ms = []
    for df in dfs:
        for s, g in df.groupby("sys"):
            if len(g) >= 3:
                ms.append(np.mean(np.log(np.diff(np.log(g.P.values)))))
    ms = np.array(ms)
    return ms.mean(), np.sqrt(max(ms.var() - SIGMA ** 2 / 2.5, 0.01))  # rough deconvolution of per-system noise


def gap_bf_and_window(x, i, tab, mu_m, tau):
    L = np.log(np.diff(x))
    prior = stats.norm.pdf(thg.MG, mu_m, tau); prior /= prior.sum()
    z = L[None, :] - thg.MG[:, None]
    f0 = np.interp(z, thg.XG, tab[0], left=1e-300, right=1e-300)
    f1 = np.interp(z, thg.XG, tab[1], left=1e-300, right=1e-300)
    base = np.log(f0).sum(1)
    l0 = base + np.log(prior + 1e-300)
    l1 = base - np.log(f0[:, i]) + np.log(f1[:, i]) + np.log(prior + 1e-300)
    m0, m1 = l0.max(), l1.max()
    logbf = (m1 + np.log(np.exp(l1 - m1).sum())) - (m0 + np.log(np.exp(l0 - m0).sum()))
    mw = np.exp(l1 - m1); mw /= mw.sum()
    G = x[i + 1] - x[i]
    u, lik = thg.predict_split(G, SIGMA, mw, ngrid=600)
    du = u[1] - u[0]
    order = np.argsort(-lik); c = np.cumsum(lik[order]) * du
    def hpd(level):
        sel = u[order[: np.searchsorted(c, level) + 1]]
        return x[i] + sel.min(), x[i] + sel.max()
    mode = x[i] + u[np.argmax(lik)]
    return logbf, mode, hpd(0.68), hpd(0.95)


def build(df, label, tab, mu_m, tau, snr_col="snr"):
    rows = []
    for s, g in df.groupby("sys"):
        if len(g) < 2: continue
        P = g.P.values; x = np.log(P); R = g.R.values; ms = g.mstar.values[0]
        S = g[snr_col].values if snr_col in g else np.full(len(P), np.nan)
        for i in range(len(P) - 1):
            logbf, mode, h68, h95 = gap_bf_and_window(x, i, tab, mu_m, tau)
            Pp = np.exp(mode); Rp = np.sqrt(R[i] * R[i + 1])
            si = S[i] * (Rp / R[i]) ** 2 * (Pp / P[i]) ** (-1 / 3); so = S[i + 1] * (Rp / R[i + 1]) ** 2 * (Pp / P[i + 1]) ** (-1 / 3)
            Mp = mass_from_radius(Rp)
            rows.append(dict(sample=label, sys=s, n=len(P), gap=i, P_in=P[i], P_out=P[i + 1], R_in=R[i], R_out=R[i + 1],
                             logBF=logbf, P_pred=Pp, P68_lo=np.exp(h68[0]), P68_hi=np.exp(h68[1]),
                             P95_lo=np.exp(h95[0]), P95_hi=np.exp(h95[1]), R_pred=Rp, SNR_pred=np.sqrt(si * so),
                             dH_in=mutual_hill(P[i], Pp, mass_from_radius(R[i]), Mp, ms),
                             dH_out=mutual_hill(Pp, P[i + 1], Mp, mass_from_radius(R[i + 1]), ms), mstar=ms))
    return pd.DataFrame(rows)


def tess_systems():
    t = pd.read_csv(DATA / "exofop_toi.csv")
    bad = ["FP", "FA", "EB", "NEB", "BEB", "IS", "V", "O"]
    t = t[~t["TFOPWG Disposition"].isin(bad) & ~t["TESS Disposition"].isin(bad)]
    t = t.rename(columns={"TIC ID": "sys", "Period (days)": "P", "Planet Radius (R_Earth)": "R", "Planet SNR": "snr",
                          "Stellar Mass (M_Sun)": "mstar"})
    t = t.dropna(subset=["P", "R"]); t = t[t.P > 0]
    t["mstar"] = t.mstar.fillna(1.0)
    return t.sort_values(["sys", "P"])


if __name__ == "__main__":
    k = kepler_dr25_systems(); tt = tess_systems()
    mu_m, tau = pop_scale([k, confirmed_transit_systems()])
    print("population log-gap scale: mu=%.3f (median P ratio %.2f) tau=%.3f" % (mu_m, np.exp(np.exp(mu_m)), tau))
    tab = thg.fn_table(SIGMA)
    out = pd.concat([build(k, "Kepler", tab, mu_m, tau), build(tt, "TESS", tab, mu_m, tau)])
    out["stable_room"] = (out.dH_in > 8) & (out.dH_out > 8)
    out.to_csv(RES / "w6_predictions_all.csv", index=False)
    for lab in ["Kepler", "TESS"]:
        o = out[out["sample"] == lab]
        print(lab, "gaps:", len(o), " logBF>1:", (o.logBF > 1).sum(), " logBF>2:", (o.logBF > 2).sum(),
              " with room:", ((o.logBF > 1) & o.stable_room).sum())
