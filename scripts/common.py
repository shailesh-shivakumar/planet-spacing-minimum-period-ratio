"""Shared helpers: system building, mass-radius, Hill spacing."""
import numpy as np, pandas as pd, pathlib
if not hasattr(np, "trapezoid"): np.trapezoid = np.trapz  # numpy<2 shim (triceratops pinned numpy 1.26)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
MEARTH_MSUN = 3.003e-6


def mass_from_radius(r):
    """Chen & Kipping 2017 mean relation, inverted deterministically (Earth units).
    Terran R=1.008 M^0.279 (M<2.04), Neptunian R=0.808 M^0.589 (M<131.6); larger -> 1 MJ."""
    r = np.asarray(r, float)
    m = np.where(r < 1.23, (r / 1.008) ** (1 / 0.279), (r / 0.808) ** (1 / 0.589))
    m = np.where(r >= 12.0, 318.0, np.minimum(m, 318.0))
    return m


def mutual_hill(p1, p2, m1, m2, mstar):
    """Mutual Hill separation Delta = (a2-a1)/R_H,mutual, with a from Kepler's law (a in units a1)."""
    a1 = p1 ** (2 / 3); a2 = p2 ** (2 / 3)
    mu = (m1 + m2) * MEARTH_MSUN / mstar
    rh = ((mu / 3) ** (1 / 3)) * (a1 + a2) / 2
    return (a2 - a1) / rh


def kepler_dr25_systems(min_score=None, drop_fp=True, src="koi_dr25"):
    k = pd.read_csv(DATA / f"{src}.csv")
    if drop_fp:
        k = k[k.koi_pdisposition == "CANDIDATE"]
    if min_score is not None:
        k = k[k.koi_score >= min_score]
    k = k.dropna(subset=["koi_period", "koi_prad"])
    k = k.rename(columns={"kepid": "sys", "koi_period": "P", "koi_prad": "R", "koi_smass": "mstar",
                          "koi_srad": "rstar", "koi_model_snr": "snr"})
    k["mstar"] = k.mstar.fillna(1.0)
    k["n"] = k.groupby("sys").P.transform("size")
    return k.sort_values(["sys", "P"])


def confirmed_transit_systems():
    p = pd.read_csv(DATA / "pscomppars.csv")
    p = p[p.tran_flag == 1].dropna(subset=["pl_orbper"])
    p = p.rename(columns={"hostname": "sys", "pl_orbper": "P", "pl_rade": "R", "st_mass": "mstar"})
    p["mstar"] = p.mstar.fillna(1.0)
    p["n"] = p.groupby("sys").P.transform("size")
    return p.sort_values(["sys", "P"])


def adjacent_pairs(df, mass_col=None):
    rows = []
    for s, g in df.groupby("sys"):
        if len(g) < 2:
            continue
        P = g.P.values; R = g.R.values
        M = g[mass_col].values if mass_col else mass_from_radius(R)
        ms = g.mstar.values[0]
        for i in range(len(g) - 1):
            rows.append(dict(sys=s, n=len(g), i=i, P1=P[i], P2=P[i + 1], R1=R[i], R2=R[i + 1],
                             pr=P[i + 1] / P[i], dH=mutual_hill(P[i], P[i + 1], M[i], M[i + 1], ms)))
    return pd.DataFrame(rows)


def gap_ratios(df):
    """Adjacent-gap ratio r = min(s_i,s_{i+1})/max(...) with s = log period gaps (Oganesyan-Huse)."""
    rows = []
    for s, g in df.groupby("sys"):
        if len(g) < 3:
            continue
        x = np.log(g.P.values)
        d = np.diff(x)
        for i in range(len(d) - 1):
            rows.append(dict(sys=s, n=len(g), i=i, s1=d[i], s2=d[i + 1],
                             r=min(d[i], d[i + 1]) / max(d[i], d[i + 1]), rt=d[i + 1] / d[i]))
    return pd.DataFrame(rows)


def lissauer_systems(status_first="P"):
    """Lissauer et al. 2024 PSJ 5, 152 catalogue (data/lissauer2024.csv): planet candidates (Status[0]=='P'),
    excluding mono-transits (negative period)."""
    k = pd.read_csv(DATA / "lissauer2024.csv")
    k = k[(k.Status.str[0] == status_first) & (k.Period > 0)].dropna(subset=["Period", "Rp"])
    k = k.rename(columns={"KIC": "sys", "Period": "P", "Rp": "R", "Mstar": "mstar", "SN": "snr"})
    k["mstar"] = k.mstar.fillna(1.0)
    k["n"] = k.groupby("sys").P.transform("size")
    return k.sort_values(["sys", "P"])
