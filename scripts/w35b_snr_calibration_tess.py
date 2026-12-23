"""W35: calibrate our injection SNR scale (depth/sigma*sqrt(n_in) on the frozen-pipeline light curve) against the
catalogue SNR (Lissauer 2024 'SN' for Kepler; ExoFOP 'Planet SNR' for TESS), using known planets with catalogue
SNR 7-30 in the cached light curves of our targets. Output: median ratio ours/catalogue."""
import glob, numpy as np, pandas as pd
from common import *
from lcfetch import get_lc, LCDIR
from lcsearch import prep, bin_lc
import w11_search as W
W.init()
L = pd.read_csv(DATA / "lissauer2024.csv"); T = pd.read_csv(DATA / "exofop_toi.csv")
out = []
for f in sorted(LCDIR.glob("TESS_*.npz")):
    mission, ident = f.stem.split("_"); ident = int(ident)
    if mission == "Kepler":
        cat = [(r.Period, r.T0 + 67.0, r.TDur / 24, r.SN) for r in L[(L.KIC == ident) & (L.Period > 0)].itertuples() if r.Status[0] == "P"]
    else:
        g = T[T["TIC ID"] == ident]
        cat = [(r["Period (days)"], r["Epoch (BJD)"] - 2457000, r["Duration (hours)"] / 24, r["Planet SNR"]) for _, r in g.iterrows()]
    cat = [c for c in cat if np.isfinite(c[3]) and 7 <= c[3] <= 30 and np.isfinite(c[1]) and np.isfinite(c[0]) and c[0] > 0]
    if not cat: continue
    t, fl, e, _ = get_lc(mission, ident)
    if mission == "TESS": t, fl, e = bin_lc(t, fl, e, 20 / 1440)
    allk = W.known_for(mission, ident)
    for P, t0, dur, snr in cat[:2]:
        others = [k for k in allk if abs(k[0] / P - 1) > 0.01]
        try:
            tt, ff, ee = prep(t, fl, e, others)
        except Exception:
            continue
        ph = ((tt - t0 + 0.5 * P) % P) - 0.5 * P
        intr = np.abs(ph) < dur / 2; near = (np.abs(ph) > dur) & (np.abs(ph) < 3 * dur)
        if intr.sum() < 5: continue
        sig = 1.4826 * np.median(np.abs(ff - np.median(ff)))
        d = np.median(ff[near]) - np.mean(ff[intr])
        out.append(dict(mission=mission, id=ident, P=P, cat_snr=snr, our_snr=d / sig * np.sqrt(intr.sum())))
    if len(out) > 120: break
d = pd.DataFrame(out); d["ratio"] = d.our_snr / d.cat_snr
d.to_csv(RES / "w35_snr_calibration_tess.csv", index=False)
for m, g in d.groupby("mission"):
    print(f"{m}: N={len(g)} median ours/catalogue = {g.ratio.median():.2f} (IQR {g.ratio.quantile(0.25):.2f}-{g.ratio.quantile(0.75):.2f})")
