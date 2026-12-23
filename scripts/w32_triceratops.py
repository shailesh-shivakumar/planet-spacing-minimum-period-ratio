"""W32: TRICERATOPS false-positive probability for a TESS candidate.
Aperture pixels from the SPOC TPF of a few sectors (APERTURE bit 2 = optimal aperture).
Usage: w32_triceratops.py TIC P t0 dur_days depth_ppm sectorA,sectorB,..."""
import sys, io, numpy as np, requests
from astropy.io import fits
from lcfetch import tess_urls, get_lc, S
from lcsearch import prep, bin_lc
import w11_search as W
import triceratops.triceratops as tr

tic = int(sys.argv[1]); P, t0, dur, depth = map(float, sys.argv[2:6]); secs = [int(s) for s in sys.argv[6].split(",")]
W.init()
urls = dict(tess_urls(tic))
aps = []
for s in secs:
    u = urls[s].replace("-s_lc.fits", "-s_tp.fits")
    r = S.get(u, timeout=600); r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as h:
        ap = h[2].data; c0 = h[1].header["1CRV5P"]; r0 = h[1].header["2CRV5P"]
    yy, xx = np.where((ap & 2) > 0)
    aps.append(np.column_stack([xx + c0, yy + r0]))
    print("sector", s, "aperture pixels", len(xx), flush=True)
target = tr.target(ID=tic, sectors=np.array(secs))
print(target.stars.head(10).to_string(), flush=True)
target.calc_depths(tdepth=depth * 1e-6, all_ap_pixels=aps)
print(target.stars[["ID", "Tmag", "sep (arcsec)", "fluxratio", "tdepth"]].head(10).to_string(), flush=True)
t, f, e, _ = get_lc("TESS", tic); t, f, e = bin_lc(t, f, e, 20 / 1440)
tt, ff, ee = prep(t, f, e, W.known_for("TESS", tic))
ph = ((tt - t0 + 0.5 * P) % P) - 0.5 * P
m = np.abs(ph) < 3 * dur
sig = 1.4826 * np.median(np.abs(ff - np.median(ff)))
target.calc_probs(time=ph[m], flux_0=ff[m], flux_err_0=sig, P_orb=P, parallel=False)
print("FPP = %.4f  NFPP = %.4f" % (target.FPP, target.NFPP))
print(target.probs.to_string())
