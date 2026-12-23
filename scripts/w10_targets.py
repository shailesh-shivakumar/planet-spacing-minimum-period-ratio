"""W10: target list for the targeted gap search (pre-registration candidate list).

Law (W5 v5 nested CV winner): given neighbours P_in < P_out, a missing planet is log-uniform in
[1.4 P_in, P_out / 1.4]. A gap is searchable if P_out/P_in >= 2.2.
TESS: non-FP TOI multis with SPOC 2-min data (index data/tess_spoc_index.tsv), P_out <= 60 d.
Kepler: Lissauer 2024 PC multis, P_out <= 300 d.
Expected SNR of a "pea" at the window centre (radius = geometric mean of neighbours) is listed for prioritising.
"""
import numpy as np, pandas as pd
from common import *

X = 1.4


def gaps(df, mission, snr_col):
    rows = []
    for s, g in df.groupby("sys"):
        if len(g) < 2: continue
        P = g.P.values; R = g.R.values; S = g[snr_col].values
        for i in range(len(P) - 1):
            if P[i + 1] / P[i] < 2.2: continue
            lo, hi = X * P[i], P[i + 1] / X
            Pc = np.sqrt(lo * hi); Rp = np.sqrt(R[i] * R[i + 1])
            si = S[i] * (Rp / R[i]) ** 2 * (Pc / P[i]) ** (-1 / 3); so = S[i + 1] * (Rp / R[i + 1]) ** 2 * (Pc / P[i + 1]) ** (-1 / 3)
            rows.append(dict(mission=mission, id=int(s), n=len(P), gap=i, P_in=P[i], P_out=P[i + 1], R_in=R[i], R_out=R[i + 1],
                             P_lo=lo, P_hi=hi, R_pea=Rp, SNR_pea=np.sqrt(si * so), mstar=g.mstar.values[0],
                             rstar=g.rstar.values[0] if "rstar" in g else np.nan))
    return pd.DataFrame(rows)


def known_ephemerides():
    t = pd.read_csv(DATA / "exofop_toi.csv")
    eph = {}
    for r in t.itertuples():
        P = getattr(r, "_34") if False else r[t.columns.get_loc("Period (days)") + 1]
        T0 = r[t.columns.get_loc("Epoch (BJD)") + 1]; D = r[t.columns.get_loc("Duration (hours)") + 1]
        if np.isfinite(P) and P > 0 and np.isfinite(T0):
            eph.setdefault(int(r[1]), []).append((float(P), float(T0) - 2457000.0, float(D) / 24 if np.isfinite(D) else 0.2))
    return eph


if __name__ == "__main__":
    from w6_predict import tess_systems
    t = tess_systems(); t = t.rename(columns={"Stellar Radius (R_Sun)": "rstar"})
    idx = pd.read_csv(DATA / "tess_spoc_index.tsv", sep="\t", header=None, names=["tic", "sector", "url"])
    nsec = idx.groupby("tic").sector.nunique()
    tg = gaps(t, "TESS", "snr")
    tg["n_spoc_sectors"] = tg.id.map(nsec).fillna(0).astype(int)
    tg = tg[(tg.P_out <= 60) & (tg.n_spoc_sectors > 0)]
    k = lissauer_systems(); k = k.rename(columns={"Rstar": "rstar"})
    kg = gaps(k, "Kepler", "snr"); kg = kg[kg.P_out <= 300]
    out = pd.concat([tg, kg], ignore_index=True)
    out["target_id"] = out.mission + "_" + out.id.astype(str) + "_g" + out.gap.astype(str)
    out.to_csv(RES / "w10_targets.csv", index=False)
    print(out.groupby("mission").size().to_dict())
    print(out.groupby("mission").SNR_pea.describe().round(1))
