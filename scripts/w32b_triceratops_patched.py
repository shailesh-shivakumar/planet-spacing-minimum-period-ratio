"""W32b: TRICERATOPS FPP with TessCut replaced by the SPOC target-pixel files (TessCut downloads failed with SSL
errors on 21 Dec 2026). The TPF WCS (hdu[2]) and FLUX-column origin (1CRV5P/2CRV5P, copied into 1CRV4P/2CRV4P)
give the star pixel coordinates. Usage: w32b_triceratops_patched.py TIC P t0 dur_days depth_ppm sectors"""
import sys, io, numpy as np
from astropy.io import fits
from lcfetch import tess_urls, get_lc, S
from lcsearch import prep, bin_lc
import w11_search as W
import triceratops.triceratops as trmod

tic = int(sys.argv[1]); P, t0, dur, depth = map(float, sys.argv[2:6]); secs = [int(s) for s in sys.argv[6].split(",")]
W.init()
urls = dict(tess_urls(tic)); TPF = {}; aps = []
for s in secs:
    r = S.get(urls[s].replace("-s_lc.fits", "-s_tp.fits"), timeout=600); r.raise_for_status()
    h = fits.open(io.BytesIO(r.content)); h[1].header["1CRV4P"] = h[1].header["1CRV5P"]; h[1].header["2CRV4P"] = h[1].header["2CRV5P"]
    TPF[s] = h
    ap = h[2].data; yy, xx = np.where((ap & 2) > 0)
    aps.append(np.column_stack([xx + h[1].header["1CRV5P"], yy + h[1].header["2CRV5P"]]))
    print("sector", s, "aperture pixels", len(xx), flush=True)


class _Cut:
    def __init__(self, h): self.hdu = h


class _Search:
    def __init__(self, sector): self.sector = sector
    def download_all(self, cutout_size=None): return [_Cut(TPF[self.sector])]


trmod.lightkurve.search_tesscut = lambda target=None, sector=None: _Search(sector)
target = trmod.target(ID=tic, sectors=np.array(secs))
target.calc_depths(tdepth=depth * 1e-6, all_ap_pixels=aps)
print(target.stars[["ID", "Tmag", "sep (arcsec)", "fluxratio", "tdepth"]].head(12).to_string(), flush=True)
t, f, e, _ = get_lc("TESS", tic); t, f, e = bin_lc(t, f, e, 20 / 1440)
tt, ff, ee = prep(t, f, e, W.known_for("TESS", tic))
ph = ((tt - t0 + 0.5 * P) % P) - 0.5 * P
m = np.abs(ph) < 3 * dur
sig = 1.4826 * np.median(np.abs(ff - np.median(ff)))
target.calc_probs(time=ph[m], flux_0=ff[m], flux_err_0=sig, P_orb=P, parallel=False)
print("FPP = %.4f  NFPP = %.4f" % (target.FPP, target.NFPP), flush=True)
print(target.probs.to_string())
