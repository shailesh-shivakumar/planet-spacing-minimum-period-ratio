"""W28: centroid-motion test for a TESS candidate using MOM_CENTR1/2 from SPOC LC files, and a SAP-flux check.
Usage: w28_centroid.py TIC P t0 dur_days"""
import sys, io, numpy as np, requests
from astropy.io import fits
from concurrent.futures import ThreadPoolExecutor
from lcfetch import tess_urls, S
from wotan import flatten

tic = int(sys.argv[1]); P, t0, dur = map(float, sys.argv[2:5])
import w11_search as W
W.init()
KNOWN = W.known_for("TESS", tic)


def read(u):
    for a in range(3):
        try:
            r = S.get(u, timeout=180); r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as h:
                d = h[1].data; sec = h[0].header.get("SECTOR"); cam = h[0].header.get("CAMERA"); ccd = h[0].header.get("CCD")
                q = d["QUALITY"] == 0
                cols = {k: np.array(d[k], float)[q] for k in ["TIME", "PDCSAP_FLUX", "SAP_FLUX", "MOM_CENTR1", "MOM_CENTR2"]}
                cols["sector"] = sec; cols["cam"] = cam; cols["ccd"] = ccd
                return cols
        except Exception as ex:
            err = ex
    return None


urls = [u for _, u in tess_urls(tic)]
with ThreadPoolExecutor(8) as ex:
    parts = [p for p in ex.map(read, urls) if p is not None]
res = []
for p in parts:
    t = p["TIME"]; ok = np.isfinite(t)
    for k in ["PDCSAP_FLUX", "SAP_FLUX", "MOM_CENTR1", "MOM_CENTR2"]: ok &= np.isfinite(p[k])
    for Pk, tk, dk in KNOWN:
        if abs(Pk / P - 1) < 0.01: continue
        phk = ((p["TIME"] - tk + 0.5 * Pk) % Pk) - 0.5 * Pk; ok &= np.abs(phk) > 1.25 * dk + 0.02
    t = p["TIME"][ok]
    if t.size < 100: continue
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    intr = np.abs(ph) < dur / 2; near = (np.abs(ph) > dur) & (np.abs(ph) < 4 * dur)
    if intr.sum() < 3: continue
    row = dict(sector=p["sector"], cam=p["cam"], ccd=p["ccd"], nin=int(intr.sum()))
    for k in ["PDCSAP_FLUX", "SAP_FLUX", "MOM_CENTR1", "MOM_CENTR2"]:
        y = p[k][ok]
        tr = flatten(t, y, method="biweight", window_length=0.75, return_trend=True)[1]
        r = y - tr if "CENTR" in k else y / tr - 1
        sig = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r)))
        row[k] = (np.nanmedian(r[near]) - np.nanmean(r[intr]), sig / np.sqrt(intr.sum()))
    res.append(row)
print(f"{len(res)} sectors with in-transit points")
tot = {}
for k in ["PDCSAP_FLUX", "SAP_FLUX", "MOM_CENTR1", "MOM_CENTR2"]:
    v = np.array([r[k][0] for r in res]); e = np.array([r[k][1] for r in res]); w = 1 / e ** 2
    m = np.nansum(w * v) / np.nansum(w); s = 1 / np.sqrt(np.nansum(w))
    tot[k] = (m, s)
    unit = "ppm" if "FLUX" in k else "mpix"
    sc = 1e6 if "FLUX" in k else 1e3
    print(f"{k:12s}: weighted in-transit deficit {m*sc:+.3f} +- {s*sc:.3f} {unit}  (chi2/dof of sector values {np.nansum(w*(v-m)**2)/max(len(v)-1,1):.2f})")
for r in res:
    print(f"  S{r['sector']} cam{r['cam']} ccd{r['ccd']} nin={r['nin']} PDC {r['PDCSAP_FLUX'][0]*1e6:+.0f}+-{r['PDCSAP_FLUX'][1]*1e6:.0f}  SAP {r['SAP_FLUX'][0]*1e6:+.0f}  dx {r['MOM_CENTR1'][0]*1e3:+.2f}+-{r['MOM_CENTR1'][1]*1e3:.2f} dy {r['MOM_CENTR2'][0]*1e3:+.2f}+-{r['MOM_CENTR2'][1]*1e3:.2f} mpix")
