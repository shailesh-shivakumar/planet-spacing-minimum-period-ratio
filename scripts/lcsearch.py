"""Targeted transit search in a predicted period window (TESS or Kepler light curves).

get_lc -> mask known planets -> wotan biweight detrend -> TLS restricted to [Pmin, Pmax].
Controls: the same search on the inverted light curve (false-alarm reference), and injection-recovery.
Light curves are cached as small npz files in data/lc/.
"""
import warnings, numpy as np, pathlib, time
warnings.filterwarnings("ignore")
import lightkurve as lk
from wotan import flatten
from transitleastsquares import transitleastsquares, cleaned_array

ROOT = pathlib.Path(__file__).resolve().parents[1]
LCDIR = ROOT / "data" / "lc"; LCDIR.mkdir(parents=True, exist_ok=True)


def get_lc(target, mission="TESS", bin_min=None):
    """Return (t, f, e, info). target: 'TIC 123' or 'KIC 123'. Cached."""
    key = target.replace(" ", "_")
    cache = LCDIR / f"{key}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["t"], z["f"], z["e"], z["info"].item()
    for attempt in range(3):
        try:
            if mission == "TESS":
                sr = lk.search_lightcurve(target, mission="TESS")
                if len(sr) == 0:
                    return None
                authors = [a for a in ["SPOC", "TESS-SPOC", "QLP"] if (sr.author == a).any()]
                # prefer SPOC 120 s; for sectors without SPOC, add TESS-SPOC / QLP
                chosen, sectors = [], set()
                for a in authors:
                    s_a = sr[sr.author == a]
                    if a == "SPOC":
                        s_a = s_a[s_a.exptime.value == 120] if (s_a.exptime.value == 120).any() else s_a
                    for row in s_a:
                        sec = row.mission[0]
                        if sec not in sectors:
                            chosen.append(row); sectors.add(sec)
                lcs = []
                for row in chosen:
                    try:
                        lc = row.download(quality_bitmask="default")
                        col = "pdcsap_flux" if "pdcsap_flux" in lc.colnames else ("kspsap_flux" if "kspsap_flux" in lc.colnames else "flux")
                        lc = lc.select_flux(col).remove_nans().normalize()
                        lcs.append(lc)
                    except Exception as e:
                        print("  dl fail", row.author[0], row.mission[0], str(e)[:80])
                authors_used = sorted({r.author[0] for r in chosen})
            else:
                sr = lk.search_lightcurve(target, mission="Kepler", author="Kepler", cadence="long")
                if len(sr) == 0:
                    return None
                lcs = [lc.select_flux("pdcsap_flux").remove_nans().normalize() for lc in sr.download_all(quality_bitmask="default")]
                authors_used = ["Kepler"]
            break
        except Exception as e:
            print("  search/download error", str(e)[:120]); time.sleep(5)
    else:
        return None
    if not lcs:
        return None
    t = np.concatenate([l.time.value for l in lcs]); f = np.concatenate([l.flux.value for l in lcs])
    e = np.concatenate([l.flux_err.value for l in lcs])
    o = np.argsort(t); t, f, e = t[o], f[o], e[o]
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e)
    t, f, e = t[ok], f[ok], e[ok]
    if bin_min:
        t, f, e = bin_lc(t, f, e, bin_min / 1440)
    info = dict(n_lc=len(lcs), authors=authors_used, span=float(t.max() - t.min()), npts=len(t))
    np.savez_compressed(cache, t=t, f=f.astype(np.float32), e=e.astype(np.float32), info=info)
    return t, f, e, info


def bin_lc(t, f, e, dt):
    b = np.floor((t - t.min()) / dt).astype(int)
    u, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
    tb = np.bincount(inv, t) / cnt; fb = np.bincount(inv, f) / cnt
    eb = np.sqrt(np.bincount(inv, e ** 2)) / cnt
    return tb, fb, eb


def mask_known(t, known, pad=1.5):
    """known: list of (P, t0, dur_days). Returns boolean keep mask."""
    keep = np.ones(t.size, bool)
    for P, t0, dur in known:
        ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
        keep &= np.abs(ph) > pad * dur / 2 + 0.02
    return keep


def detrend(t, f, window=0.75):
    fl = flatten(t, f, method="biweight", window_length=window, return_trend=False)
    return fl


def clip_upper(t, f, e, nsig=4):
    med = np.nanmedian(f); mad = 1.4826 * np.nanmedian(np.abs(f - med))
    ok = np.isfinite(f) & (f < med + nsig * mad)
    return t[ok], f[ok], e[ok]


def tls_window(t, f, e, pmin, pmax, mstar=1.0, rstar=1.0, oversample=5, threads=4):
    model = transitleastsquares(t, f, e, verbose=False)
    r = model.power(period_min=pmin, period_max=pmax, oversampling_factor=oversample,
                    M_star=mstar, R_star=rstar, M_star_min=0.1, M_star_max=2.5, R_star_min=0.1, R_star_max=5,
                    use_threads=threads, show_progress_bar=False, use_snr_for_sde=False)
    return dict(sde=float(r.SDE), snr=float(r.snr), P=float(r.period), t0=float(r.T0), depth=float(1 - r.depth),
                dur=float(r.duration), ntr=int(r.distinct_transit_count), odd_even=float(r.odd_even_mismatch),
                rp_rs=float(r.rp_rs), fap=float(r.FAP) if r.FAP is not None else np.nan,
                per_tr_snr=[float(x) for x in np.atleast_1d(r.snr_per_transit)][:200])


def clip_single_events(t, f, e, box=0.125, nsig=5.0, pad=0.25):
    """Remove strong isolated dips (leaked transits of known planets with TTVs, artefacts): any box of
    width `box` d whose mean flux is < -nsig sigma_box below 1 is masked with +-pad d."""
    sig = 1.4826 * np.median(np.abs(f - np.median(f)))
    cad = np.median(np.diff(t)); nb = max(int(round(box / cad)), 1)
    k = np.ones(nb) / nb
    m = np.convolve(f - 1, k, mode="same")
    sb = sig / np.sqrt(nb)
    bad_t = t[m < -nsig * sb]
    keep = np.ones(t.size, bool)
    if bad_t.size:
        idx = np.searchsorted(bad_t, t)
        near = np.minimum(np.abs(t - bad_t[np.clip(idx - 1, 0, bad_t.size - 1)]), np.abs(t - bad_t[np.clip(idx, 0, bad_t.size - 1)]))
        keep = near > pad
    return t[keep], f[keep], e[keep], (~keep).mean()


def refine_known(t, f, e, known, frac=0.003):
    """Re-fit each known planet's period and epoch on this light curve (narrow BLS around the catalogue
    period) so masking does not leak transits when catalogue ephemerides have drifted."""
    from astropy.timeseries import BoxLeastSquares
    out = []
    for P, t0, dur in known:
        try:
            base = t.max() - t.min()
            nP = int(min(4000, max(200, 2 * frac * P * base / (0.1 * dur * P) * 4)))
            periods = np.linspace(P * (1 - frac), P * (1 + frac), nP)
            durs = np.clip(np.array([0.6, 0.8, 1.0, 1.25]) * dur, 0.01, 0.5 * P)
            r = BoxLeastSquares(t, f, dy=e).power(periods, durs, objective="snr")
            i = int(np.nanargmax(r.power))
            if r.depth_snr[i] > 7:
                out.append((float(periods[i]), float(r.transit_time[i]), dur)); out.append((P, t0, dur))
            else:
                out.append((P, t0, dur))
        except Exception:
            out.append((P, t0, dur))
    return out


def prep(t, f, e, known, window=0.75, pad=2.5, clip=True, refine=True):
    if refine and known:
        fl0 = detrend(t, f, window); ok0 = np.isfinite(fl0)
        known = refine_known(t[ok0], fl0[ok0], e[ok0], known)
    keep = mask_known(t, known, pad=pad)
    t, f, e = t[keep], f[keep], e[keep]
    fl = detrend(t, f, window)
    ok = np.isfinite(fl)
    t, fl, e = t[ok], fl[ok], e[ok]
    t, fl, e = clip_upper(t, fl, e)
    if clip:
        t, fl, e, _ = clip_single_events(t, fl, e)
    return t, fl, e


def inject_box(t, f, P, t0, depth, dur):
    ph = ((t - t0 + 0.5 * P) % P) - 0.5 * P
    g = f.copy(); g[np.abs(ph) < dur / 2] -= depth
    return g


def bls_window(t, f, e, pmin, pmax, mstar=1.0, rstar=1.0, oversample=2, top=3, nfmax=600_000):
    """Fast BLS (astropy, C) over [pmin, pmax] with a frequency grid matched to the shortest plausible duration.
    Returns SDE of the 'snr' objective spectrum and the top peaks (period, t0, duration, depth, snr)."""
    from astropy.timeseries import BoxLeastSquares
    base = t.max() - t.min()
    # expected central-transit duration for a circular orbit (days), ~13 h (P/365)^(1/3) rho^-1/3
    dur = lambda P: 0.54 * (P / 365.25) ** (1 / 3) * rstar / mstar ** (1 / 3)
    qmin = 0.5 * dur(pmin) / pmax
    fmin, fmax = 1 / pmax, 1 / pmin
    df = qmin / (base * oversample) * 1.0
    nf = int((fmax - fmin) / df) + 1
    if nf > nfmax:
        nf = nfmax  # grid coarser than ideal for very long, sparse baselines (multi-year TESS)
    freqs = np.linspace(fmin, fmax, nf)
    periods = np.sort(1 / freqs)
    durations = np.unique(np.clip(np.geomspace(0.4 * dur(pmin), 1.5 * dur(pmax), 8), 0.02, 0.9 * pmin))
    bls = BoxLeastSquares(t, f, dy=e)
    r = bls.power(periods, durations, objective="snr")
    pw = np.asarray(r.power)
    good = np.isfinite(pw)
    sde = (pw - np.nanmean(pw[good])) / np.nanstd(pw[good])
    order = np.argsort(-np.nan_to_num(sde))
    peaks, used = [], []
    for i in order:
        P = periods[i]
        if any(abs(P / u - 1) < 0.01 for u in used): continue
        used.append(P)
        peaks.append(dict(P=float(P), sde=float(sde[i]), snr=float(r.depth_snr[i]), depth=float(r.depth[i]),
                          dur=float(r.duration[i]), t0=float(r.transit_time[i])))
        if len(peaks) >= top: break
    return dict(sde=peaks[0]["sde"], P=peaks[0]["P"], snr=peaks[0]["snr"], depth=peaks[0]["depth"],
                dur=peaks[0]["dur"], t0=peaks[0]["t0"], nperiods=int(nf), peaks=peaks)
