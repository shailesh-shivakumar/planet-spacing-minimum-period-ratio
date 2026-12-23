"""W16: prospective (pre-registered) prediction list for TESS multis.

For every adjacent pair of non-FP TOIs on the same star with P_out/P_in >= 2.2 and P_out <= 100 d:
  window  = [1.46 P_in, P_out/1.46] (exclusion law, W14b best c), log-uniform inside
  p_tr    = conditional transit probability given both neighbours transit (sigma_i = 1.5 deg; 1.0/2.0 bounds)
  R_pea   = geometric mean of neighbour radii; SNR_pea_now from alert-time neighbour SNRs (scaled)
  future  = TESS sectors >= FIRST_FUTURE in which the star falls on silicon (tess-point, Years 1-10 to S134)
  SNR_pea_future = SNR_pea_now * sqrt((n_sec_now + n_future) / n_sec_now)
"""
import numpy as np, pandas as pd, subprocess, io
from common import *
from geom import p_transit_between
import tess_stars2px as t2p

C = 1.46
FIRST_FUTURE = 108  # sectors not yet released as of 20 Dec 2026 (SPOC scripts exist up to S105)

t = pd.read_csv(DATA / "exofop_toi.csv")
bad = ["FP", "FA", "EB", "NEB", "BEB", "IS", "V", "O"]
t = t[~t["TFOPWG Disposition"].isin(bad) & ~t["TESS Disposition"].isin(bad)]
t = t.dropna(subset=["Period (days)", "Planet Radius (R_Earth)"])
t = t[t["Period (days)"] > 0].sort_values(["TIC ID", "Period (days)"])
rows = []
for tic, g in t.groupby("TIC ID"):
    if len(g) < 2: continue
    P = g["Period (days)"].values; R = g["Planet Radius (R_Earth)"].values; S = g["Planet SNR"].values
    ms = g["Stellar Mass (M_Sun)"].fillna(1).values[0]; rs = g["Stellar Radius (R_Sun)"].fillna(1).values[0]
    nsec_now = len(str(g.Sectors.values[0]).split(","))
    for i in range(len(P) - 1):
        if P[i + 1] / P[i] < 2.2 or P[i + 1] > 100: continue
        lo, hi = C * P[i], P[i + 1] / C
        Pc = np.sqrt(lo * hi); Rp = np.sqrt(R[i] * R[i + 1])
        si = S[i] * (Rp / R[i]) ** 2 * (Pc / P[i]) ** (-1 / 3); so = S[i + 1] * (Rp / R[i + 1]) ** 2 * (Pc / P[i + 1]) ** (-1 / 3)
        rows.append(dict(TIC=int(tic), TOI_in=g.TOI.values[i], TOI_out=g.TOI.values[i + 1], n=len(P), P_in=P[i], P_out=P[i + 1],
                         P_lo=lo, P_hi=hi, P_centre=Pc, R_in=R[i], R_out=R[i + 1], R_pea=Rp, SNR_pea_now=np.sqrt(si * so),
                         ptr_1p5=p_transit_between(P[i], P[i + 1], Pc, ms, rs, 1.5, n=200000),
                         ptr_1p0=p_transit_between(P[i], P[i + 1], Pc, ms, rs, 1.0, n=200000),
                         ptr_2p0=p_transit_between(P[i], P[i + 1], Pc, ms, rs, 2.0, n=200000),
                         ra=g.RA.values[0], dec=g.Dec.values[0], Tmag=g["TESS Mag"].values[0], nsec_alert=nsec_now,
                         sectors_alert=g.Sectors.values[0], mstar=ms, rstar=rs))
d = pd.DataFrame(rows)


def to_deg(ra, dec):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(ra, dec, unit=(u.hourangle, u.deg)) if isinstance(ra, str) and ":" in ra else SkyCoord(float(ra), float(dec), unit="deg")
    return c.ra.deg, c.dec.deg


fut, allsec = [], []
for r in d.itertuples():
    ra, dec = to_deg(r.ra, r.dec)
    out = t2p.tess_stars2px_function_entry(r.TIC, ra, dec)
    secs = sorted(set(int(s) for s in np.atleast_1d(out[3]) if s > 0))
    fut.append([s for s in secs if s >= FIRST_FUTURE]); allsec.append(secs)
d["future_sectors"] = [",".join(map(str, f)) for f in fut]
d["n_future"] = [len(f) for f in fut]
d["SNR_pea_future"] = d.SNR_pea_now * np.sqrt((d.nsec_alert + d.n_future) / d.nsec_alert)
d.to_csv(RES / "w16_prereg_tess.csv", index=False)
print(len(d), "TESS gaps;", (d.n_future > 0).sum(), "with future sectors (>=S%d)" % FIRST_FUTURE)
print(d[d.n_future > 0][["TIC", "TOI_in", "TOI_out", "P_lo", "P_hi", "R_pea", "SNR_pea_now", "ptr_1p5", "n_future"]].head(30).round(2).to_string())
