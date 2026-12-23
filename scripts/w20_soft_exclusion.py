"""W20: soft-exclusion null. Interior planets log-uniform between the observed end planets with acceptance
prod_i logistic((d_i - ln c)/w) over adjacent ln-period gaps d_i. Sampled by Tonks proposals with hard core
ln c - 4w followed by rejection. Fit (c, w) to six statistics: r, rho, C, sd_u, fraction of adjacent pairs with
PR < 1.3 (f13), and sd of the free-gap ratio statistic at c=1.46 (sd_w)."""
import numpy as np, pandas as pd
from scipy import stats
from common import *
from w14_exclusion_null import stats_of, tonks_interior

rng = np.random.default_rng(17)


def soft_null(obs, c, w, nrep=40, maxtry=400):
    out = []; h = np.log(c); hlo = max(h - 4 * w, 1e-4)
    for x in obs:
        n = len(x)
        for _ in range(nrep):
            for t in range(maxtry):
                z = tonks_interior(x[0], x[-1], n - 2, hlo)
                if z is None: z = x[1:-1]; break
                d = np.diff(np.concatenate([[x[0]], z, [x[-1]]]))
                if rng.random() < np.prod(1 / (1 + np.exp(-(d - h) / w))): break
            out.append(np.concatenate([[x[0]], z, [x[-1]]]))
    return out


def extra(systems):
    d = np.concatenate([np.diff(x) for x in systems])
    f = []
    for x in systems:
        g = np.diff(x) - np.log(1.46)
        for i in range(len(g) - 1):
            if g[i] > 0 and g[i + 1] > 0: f.append(g[i] / (g[i] + g[i + 1]))
    return dict(f13=np.mean(d < np.log(1.3)), sd_w=np.std(f))


def allstats(s):
    a = stats_of(s); a.update(extra(s)); return a


if __name__ == "__main__":
    df = lissauer_systems()
    obs = [np.log(g.P.values) for _, g in df.groupby("sys") if len(g) >= 3]
    so = allstats(obs)
    bs = [allstats([obs[i] for i in rng.integers(0, len(obs), len(obs))]) for _ in range(200)]
    sd = {k: np.std([b[k] for b in bs]) for k in so}
    keys = ["r", "rho", "C", "sd_u", "f13", "sd_w"]
    lines = ["observed " + " ".join(f"{k}={so[k]:.3f}+-{sd[k]:.3f}" for k in keys)]
    print(lines[0], flush=True)
    best = None
    for c in [1.45, 1.5, 1.55, 1.6, 1.65]:
        for w in [0.01, 0.04, 0.08, 0.12, 0.16]:
            sn = allstats(soft_null(obs, c, w))
            chi = sum(((so[k] - sn[k]) / sd[k]) ** 2 for k in keys)
            lines.append(f"c={c:.2f} w={w:.2f}: " + " ".join(f"{k}={sn[k]:.3f}" for k in keys) + f"  chi2(6)={chi:.1f}")
            print(lines[-1], flush=True)
            if best is None or chi < best[0]: best = (chi, c, w)
    lines.append(f"best: chi2={best[0]:.1f} c={best[1]} w={best[2]}")
    print(lines[-1])
    (RES / "w20_soft_exclusion.txt").write_text("\n".join(lines))
