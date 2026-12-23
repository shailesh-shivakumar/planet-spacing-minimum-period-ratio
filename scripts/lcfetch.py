"""Direct light-curve fetching without astroquery (MAST portal search was failing on 20 Dec 2026).

TESS SPOC 2-min: index built from per-sector curl scripts in data/tess_scripts/sN.sh.
Kepler long cadence: archive directory listing per KIC.
Returns (t, f, e, info) with PDCSAP flux normalised per file; cached to data/lc/<key>.npz.
"""
import re, io, time, pathlib, numpy as np, requests
from astropy.io import fits

ROOT = pathlib.Path(__file__).resolve().parents[1]
LCDIR = ROOT / "data" / "lc"; LCDIR.mkdir(parents=True, exist_ok=True)
TSDIR = ROOT / "data" / "tess_scripts"
IDX = ROOT / "data" / "tess_spoc_index.tsv"
S = requests.Session(); S.headers["User-Agent"] = "T06-research/1.0"


def build_tess_index():
    pat = re.compile(r"(https://\S+?tess\d+-s(\d{4})-(\d{16})-\d{4}-s_lc\.fits)")
    with open(IDX, "w") as out:
        for f in sorted(TSDIR.glob("s*.sh")):
            for line in open(f):
                m = pat.search(line)
                if m:
                    out.write(f"{int(m.group(3))}\t{int(m.group(2))}\t{m.group(1)}\n")


_tidx = None
def tess_urls(tic):
    global _tidx
    if _tidx is None:
        _tidx = {}
        for line in open(IDX):
            t, s, u = line.rstrip().split("\t")
            _tidx.setdefault(int(t), []).append((int(s), u))
    return sorted(_tidx.get(int(tic), []))


def kepler_urls(kic):
    k = f"{int(kic):09d}"
    base = f"https://archive.stsci.edu/missions/kepler/lightcurves/{k[:4]}/{k}/"
    for a in range(3):
        try:
            r = S.get(base, timeout=60)
            if r.status_code == 404: return []
            files = sorted(set(re.findall(r"kplr\d+-\d+_llc\.fits", r.text)))
            return [base + f for f in files]
        except Exception:
            time.sleep(5)
    return []


def _read(url):
    for a in range(4):
        try:
            r = S.get(url, timeout=180); r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as h:
                d = h[1].data
                t = np.array(d["TIME"], float); f = np.array(d["PDCSAP_FLUX"], float)
                e = np.array(d["PDCSAP_FLUX_ERR"], float)
                q = np.array(d["QUALITY"] if "QUALITY" in d.names else d["SAP_QUALITY"], int)
            ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (q == 0)
            med = np.nanmedian(f[ok])
            return t[ok], f[ok] / med, e[ok] / med
        except Exception as ex:
            err = ex; time.sleep(5 * (a + 1))
    print("  read fail", url[-60:], str(err)[:80])
    return None


def get_lc(mission, ident, bin_min=None):
    key = f"{mission}_{int(ident)}"
    cache = LCDIR / f"{key}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["t"], z["f"], z["e"], z["info"].item()
    urls = [u for _, u in tess_urls(ident)] if mission == "TESS" else kepler_urls(ident)
    if not urls:
        return None
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        parts = [p for p in ex.map(_read, urls) if p is not None]
    if not parts:
        return None
    t = np.concatenate([p[0] for p in parts]); f = np.concatenate([p[1] for p in parts]); e = np.concatenate([p[2] for p in parts])
    o = np.argsort(t); t, f, e = t[o], f[o], e[o]
    if bin_min:
        from lcsearch import bin_lc
        t, f, e = bin_lc(t, f, e, bin_min / 1440)
    info = dict(nfiles=len(parts), span=float(t.max() - t.min()), npts=int(t.size))
    if mission == "TESS":
        info["sectors"] = [s for s, _ in tess_urls(ident)]
    np.savez_compressed(cache, t=t, f=f.astype(np.float32), e=e.astype(np.float32), info=info)
    return t, f, e, info
