"""W15b: P(at least one intrinsic planet missing inside an observed gap | its period ratio, n_obs) from the
W15 forward model (c_true 1.5, sigma_i 1.5 deg; also 1.0/2.0 deg and 2-planet systems). Model-dependent prior
for the pre-registration list. Also reports the fraction of missing gap planets that would transit."""
import numpy as np, pandas as pd
from common import *
from w14_exclusion_null import tonks_interior
from geom import a_over_rstar

rng = np.random.default_rng(8)


def sim(c_true, sig_i, nsys=40000):
    rows = []
    for _ in range(nsys):
        n = rng.integers(3, 10); phi = rng.uniform(0.4, 0.9)
        span = (n - 1) * np.log(c_true) / phi
        x0 = np.log(4) + 0.3 * np.log(10) * rng.standard_normal()
        z = tonks_interior(x0, x0 + span, n - 2, np.log(c_true))
        x = np.concatenate([[x0], z, [x0 + span]]); P = np.exp(x)
        R = 2 * 10 ** (0.2 * rng.standard_normal()) * 10 ** (0.13 * rng.standard_normal(n))
        A = 25 * 10 ** (0.35 * rng.standard_normal())
        snr = A * (R / 2) ** 2 * (P / 10) ** (-1 / 3)
        cosI = rng.uniform(-1, 1); sinI = np.sqrt(1 - cosI ** 2)
        nz = np.array([0, sinI, cosI]); e1 = np.array([1.0, 0, 0]); e2 = np.cross(nz, e1)
        th = np.radians(sig_i) * np.sqrt(-2 * np.log(rng.random(n))); ph = rng.uniform(0, 2 * np.pi, n)
        nzp = np.cos(th) * nz[2] + np.sin(th) * (np.cos(ph) * e1[2] + np.sin(ph) * e2[2])
        tr = np.abs(nzp) * a_over_rstar(P, 1.0, 1.0) < 1
        det = tr & (snr > 7.1) & (P < 400)
        idx = np.where(det)[0]
        if len(idx) < 2: continue
        for a, b in zip(idx[:-1], idx[1:]):
            mid = np.arange(a + 1, b)
            rows.append(dict(nobs=len(idx), pr=P[b] / P[a], nmiss=len(mid), miss_tr=int(tr[mid].sum()),
                             miss_small=int((tr[mid] & (snr[mid] <= 7.1)).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    lines = []
    bins = [1.0, 1.6, 2.0, 2.2, 2.5, 3.0, 4.0, 6.0, 100]
    for sig in [1.0, 1.5, 2.0]:
        d = sim(1.5, sig)
        d["bin"] = pd.cut(d.pr, bins)
        for nob, sub in [("2", d[d.nobs == 2]), (">=3", d[d.nobs >= 3])]:
            g = sub.groupby("bin", observed=True).agg(N=("pr", "size"), p_any=("nmiss", lambda v: np.mean(v > 0)),
                                                       mean_miss=("nmiss", "mean"),
                                                       frac_missing_that_transit=("miss_tr", "sum"))
            tot = sub.groupby("bin", observed=True).nmiss.sum()
            g["frac_missing_that_transit"] = g.frac_missing_that_transit / tot.replace(0, np.nan)
            lines.append(f"\nsigma_i={sig} nobs {nob}:\n" + g.round(3).to_string())
            print(lines[-1], flush=True)
    (RES / "w15b_gap_prior.txt").write_text("\n".join(lines))
