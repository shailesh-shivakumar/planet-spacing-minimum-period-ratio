"""W4a: fit the THG model (sigma, q) to Kepler multis; synthetic recovery test first."""
import sys, numpy as np, pandas as pd
from common import *
import thg

rng = np.random.default_rng(7)


def systems_from(df, nmin=3):
    out, ids = [], []
    for s, g in df.groupby("sys"):
        if len(g) >= nmin:
            out.append(np.log(np.diff(np.log(g.P.values)))); ids.append(s)
    return out, ids


def simulate(nobs_counts, sigma, q, m_mu=np.log(0.7), m_sd=0.3):
    """Simulate observed systems with the given observed multiplicity counts."""
    sims = []
    for n, c in nobs_counts.items():
        made = 0
        while made < c:
            K = 12
            m = rng.normal(m_mu, m_sd)
            d = np.exp(m + sigma * rng.standard_normal(K - 1))
            x = np.concatenate([[0], np.cumsum(d)])
            seen = x[rng.random(K) < q]
            if len(seen) < n: continue
            st = rng.integers(0, len(seen) - n + 1)
            sims.append(np.log(np.diff(seen[st:st + n]))); made += 1
    return sims


def best(sg, qg, LL):
    a, b = np.unravel_index(np.argmax(LL), LL.shape)
    # profile 1-sigma (delta LL = 0.5) ranges
    ps = LL.max(1); pq = LL.max(0)
    rs = sg[ps > ps.max() - 0.5]; rq = qg[pq > pq.max() - 0.5]
    return sg[a], qg[b], (rs.min(), rs.max()), (rq.min(), rq.max())


if __name__ == "__main__":
    k = kepler_dr25_systems()
    obs, ids = systems_from(k)
    counts = pd.Series([len(L) + 1 for L in obs]).value_counts().to_dict()
    print("observed systems n>=3:", counts)
    if "nosim" not in sys.argv:
        for st, qt in [(0.3, 0.7), (0.4, 0.9), (0.25, 0.5)]:
            sims = simulate(counts, st, qt)
            sg, qg, LL = thg.fit(sims)
            print(f"synthetic truth sigma={st} q={qt} -> fit", best(sg, qg, LL), flush=True)
    for lab, df in [("DR25 non-FP", k), ("DR25 score>0.9", kepler_dr25_systems(min_score=0.9)),
                    ("confirmed transiting", confirmed_transit_systems())]:
        o, _ = systems_from(df)
        sg, qg, LL = thg.fit(o)
        print(f"{lab}: N={len(o)} best sigma,q,ranges =", best(sg, qg, LL),
              " LL(q=1) best = %.1f vs max %.1f" % (LL[:, -1].max(), LL.max()), flush=True)
        np.savez(RES / f"w4_thg_grid_{lab.split()[0]}_{lab.split()[-1]}.npz", sg=sg, qg=qg, LL=LL)
