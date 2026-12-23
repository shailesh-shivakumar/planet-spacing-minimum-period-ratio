"""W8: fit the Renyi-parking + thinning model (s = exclusion-length scatter, q = seen fraction) to observed
scale-free gap patterns, in two coordinates: ln P gaps, and mutual-Hill gaps (Delta_H from radius-based masses).
Compare with the lognormal THG model. Synthetic recovery first."""
import sys, numpy as np, pandas as pd
from common import *
import thg, parking

S_GRID = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
Q_GRID = np.linspace(0.4, 1.0, 13)
rng = np.random.default_rng(5)


def obs_systems(df, coord):
    out = []
    for s, g in df.groupby("sys"):
        if len(g) < 3: continue
        P = g.P.values
        if coord == "lnP":
            d = np.diff(np.log(P))
        else:
            M = mass_from_radius(g.R.values); ms = g.mstar.values[0]
            d = np.array([mutual_hill(P[i], P[i + 1], M[i], M[i + 1], ms) for i in range(len(P) - 1)])
        out.append(np.log(d))
    return out


def grid_fit(systems):
    LL = np.array([[parking.total_loglike(systems, s, q) for q in Q_GRID] for s in S_GRID])
    a, b = np.unravel_index(np.argmax(LL), LL.shape)
    pq = LL.max(0); rq = Q_GRID[pq > pq.max() - 0.5]
    ps = LL.max(1); rs = S_GRID[ps > ps.max() - 0.5]
    return S_GRID[a], Q_GRID[b], (rq.min(), rq.max()), (rs.min(), rs.max()), LL


def simulate(counts, s, q):
    seqs = parking.jammed_gaps(s, nrep=1500, L=80.0)
    out = []
    for n, c in counts.items():
        made = 0
        while made < c:
            d = seqs[rng.integers(len(seqs))]
            x = np.concatenate([[0], np.cumsum(d)])
            seen = x[rng.random(x.size) < q]
            if seen.size < n: continue
            st = rng.integers(0, seen.size - n + 1)
            out.append(np.log(np.diff(seen[st:st + n]) * np.exp(rng.normal(0, 0.3)))); made += 1
    return out


if __name__ == "__main__":
    df = lissauer_systems()
    counts = pd.Series([len(L) + 1 for L in obs_systems(df, "lnP")]).value_counts().to_dict()
    print("counts", counts, flush=True)
    for s0, q0 in [(0.2, 0.75), (0.3, 0.9), (0.1, 0.6)]:
        sim = simulate(counts, s0, q0)
        s, q, rq, rs, _ = grid_fit(sim)
        print(f"synthetic s={s0} q={q0} -> s={s} q={q:.2f} q68={rq} s68={rs}", flush=True)
    for label, d in [("Lissauer2024", df), ("confirmed transiting", confirmed_transit_systems())]:
        for coord in ["lnP", "Hill"]:
            o = obs_systems(d, coord)
            s, q, rq, rs, LL = grid_fit(o)
            # lognormal THG comparison (q free)
            sg, qg, LLt = thg.fit(o, s_grid=np.linspace(0.2, 0.8, 13), q_grid=Q_GRID)
            print(f"{label} [{coord}] N={len(o)}: PARK best s={s} q={q:.2f} q68={rq} s68={rs} LL={LL.max():.1f} | "
                  f"THG LL={LLt.max():.1f}  dLL(PARK-THG)={LL.max()-LLt.max():+.1f}", flush=True)
            np.savez(RES / f"w8_park_{label.split()[0]}_{coord}.npz", LL=LL, S=S_GRID, Q=Q_GRID)
