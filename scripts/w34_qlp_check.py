"""W34: independent-photometry check with QLP FFI light curves (MIT Quick-Look Pipeline HLSP).
Measures the in-transit depth of a candidate ephemeris in QLP SAP_FLUX (our biweight detrend), masking known TOIs.
Usage: w34_qlp_check.py TIC P t0 dur_days sector1,sector2,..."""
import sys, io, numpy as np, requests
from astropy.io import fits
from concurrent.futures import ThreadPoolExecutor
from wotan import flatten
import w10_targets

tic = int(sys.argv[1]); P, t0, dur = map(float, sys.argv[2:5]); secs = [int(s) for s in sys.argv[5].split(",")]
T = f"{tic:016d}"
S = requests.Session()


def get(s):
    u = (f"https://archive.stsci.edu/hlsps/qlp/s{s:04d}/{T[0:4]}/{T[4:8]}/{T[8:12]}/{T[12:16]}/"
         f"hlsp_qlp_tess_ffi_s{s:04d}-{T}_tess_v01_llc.fits")
    try:
        r = S.get(u, timeout=180)
        if r.status_code != 200: return None
        with fits.open(io.BytesIO(r.content)) as h:
            d = h[1].data
            q = (d["QUALITY"] == 0) & np.isfinite(d["TIME"]) & np.isfinite(d["SAP_FLUX"])
            return s, np.array(d["TIME"][q], float), np.array(d["SAP_FLUX"][q], float)
    except Exception:
        return None


with ThreadPoolExecutor(8) as ex:
    parts = [p for p in ex.map(get, secs) if p is not None]
known = w10_targets.known_ephemerides().get(tic, [])
vals = []
for s, t, f in parts:
    keep = np.ones(t.size, bool)
    for Pk, tk, dk in known:
        ph = ((t - tk + 0.5 * Pk) % Pk) - 0.5 * Pk; keep &= np.abs(ph) > 1.25 * dk + 0.02
    t, f = t[keep], f[keep]
    if t.size < 50: continue
    fl = f / flatten(t, f, method="biweight", window_length=0.75, return_trend=True)[1]
    ok = np.isfinite(fl); t, fl = t[ok], fl[ok]
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    intr = np.abs(ph) < dur / 2; near = (np.abs(ph) > dur) & (np.abs(ph) < 4 * dur)
    if intr.sum() < 2: continue
    sig = 1.4826 * np.median(np.abs(fl - np.median(fl)))
    vals.append((s, (np.median(fl[near]) - np.mean(fl[intr])) * 1e6, sig / np.sqrt(intr.sum()) * 1e6, int(intr.sum())))
v = np.array([x[1] for x in vals]); e = np.array([x[2] for x in vals]); w = 1 / e ** 2
print(f"QLP sectors downloaded {len(parts)}, with in-transit points {len(vals)}")
for x in vals: print(f"  S{x[0]}: {x[1]:+.0f} +- {x[2]:.0f} ppm (n={x[3]})")
m = np.sum(w * v) / np.sum(w); se = 1 / np.sqrt(np.sum(w))
print(f"QLP weighted depth {m:.0f} +- {se:.0f} ppm ({m/se:.1f} sigma); chi2/dof {np.sum(w*(v-m)**2)/max(len(v)-1,1):.2f}")
