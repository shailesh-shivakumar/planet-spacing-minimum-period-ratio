"""W24: out-of-sample transfer test. Laws frozen on Kepler (no refit): soft exclusion (c=1.50, w=0.04),
exclusion EXCL (1.4, 0.03), THG (sigma 0.5), Titius-Bode, log-uniform. Test sets: (a) non-Kepler confirmed systems
with n>=4 (any detection method; TESS, K2, RV, ...); (b) TESS TOI multis n>=4 (non-FP)."""
import numpy as np, pandas as pd
from common import *
import thg
from w5_loo import law_TB, law_THG, interval_cover


def soft(x, grid, c, w):
    k = np.searchsorted(x, grid); lin = grid - x[k - 1]; lout = x[k] - grid
    s = lambda d: 1 / (1 + np.exp(-(d - np.log(c)) / w))
    v = s(lin) * s(lout) + 1e-9
    return v / np.trapezoid(v, grid)


par = dict(sigma=0.5, tab=thg.fn_table(0.5), tb_floor=0.05)
laws = {"U": lambda x, g: np.ones_like(g) / (x[-1] - x[0]), "SOFT150": lambda x, g: soft(x, g, 1.50, 0.04),
        "EXCL140": lambda x, g: soft(x, g, 1.40, 0.03), "THG": lambda x, g: law_THG(x, g, par), "TB": lambda x, g: law_TB(x, g, par)}


def run(systems, label):
    rows = []
    for s, P in systems.items():
        x_all = np.log(np.sort(P))
        for j in range(1, len(x_all) - 1):
            x = np.delete(x_all, j); xt = x_all[j]
            grid = np.linspace(x[0] + 1e-4, x[-1] - 1e-4, 2000)
            row = dict(sys=s, j=j)
            for n, f in laws.items():
                d = f(x, grid); d = d / np.trapezoid(d, grid)
                row["lpd_" + n] = np.log(max(np.interp(xt, grid, d), 1e-300))
                row["c68_" + n] = interval_cover(grid, d, xt)[0]
            rows.append(row)
    r = pd.DataFrame(rows)
    out = [f"== {label}: {len(r)} held-out planets / {r.sys.nunique()} systems"]
    for n in laws:
        dl = r["lpd_" + n] - r.lpd_U; g = dl.groupby(r.sys).sum()
        se = np.std([g.sample(frac=1, replace=True, random_state=i).sum() / len(r) for i in range(300)])
        out.append(f"  {n:8s} lpd-U {dl.mean():+.3f} +- {se:.3f}  cov68 {r['c68_'+n].mean():.2f}")
    print("\n".join(out)); return out


if __name__ == "__main__":
    p = pd.read_csv(DATA / "pscomppars.csv").dropna(subset=["pl_orbper"])
    p = p[~p.hostname.str.startswith(("Kepler", "KOI"))]
    sysA = {h: g.pl_orbper.values for h, g in p.groupby("hostname") if len(g) >= 4 and g.pl_orbper.max() < 1000}
    from w6_predict import tess_systems
    t = tess_systems()
    sysB = {s: g.P.values for s, g in t.groupby("sys") if len(g) >= 4}
    lines = run(sysA, "non-Kepler confirmed n>=4 (P<1000 d)") + run(sysB, "TESS TOI multis n>=4")
    (RES / "w24_transfer.txt").write_text("\n".join(lines))
