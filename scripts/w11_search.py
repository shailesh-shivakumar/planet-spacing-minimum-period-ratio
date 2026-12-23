"""W11: run the targeted TLS search over results/w10_targets.csv (resumable; one JSON per target in
results/search/). For each gap: search the allowed window on the light curve with all known signals masked,
and on the inverted light curve (false-alarm control). Usage: w11_search.py [TESS|Kepler] [nproc]"""
import sys, json, time, traceback, numpy as np, pandas as pd
from common import *
from lcfetch import get_lc
from lcsearch import prep, bls_window, bin_lc

OUT = RES / "search"; OUT.mkdir(exist_ok=True)
L24 = None; EPH = None


def known_for(mission, ident):
    if mission == "TESS":
        return EPH.get(int(ident), [])
    d = L24[(L24.KIC == int(ident)) & (L24.Period > 0)]
    return [(r.Period, r.T0 + 67.0, max(r.TDur / 24, 0.05)) for r in d.itertuples() if np.isfinite(r.T0)]


def run_one(row):
    f = OUT / f"{row['target_id']}.json"
    if f.exists(): return
    from lcfetch import LCDIR
    if not (LCDIR / f"{row['mission']}_{int(row['id'])}.npz").exists() and "--fetch" not in sys.argv:
        return  # not prefetched yet; rerun later
    T = time.time()
    try:
        lc = get_lc(row["mission"], row["id"])
        if lc is None:
            json.dump(dict(target_id=row["target_id"], status="no_lc"), open(f, "w")); return
        t, fl, e, info = lc
        if row["mission"] == "TESS":
            t, fl, e = bin_lc(t, fl, e, 20 / 1440)
        known = known_for(row["mission"], row["id"])
        tt, ff, ee = prep(t, fl, e, known)
        ms = row["mstar"] if np.isfinite(row["mstar"]) else 1.0
        rs = row["rstar"] if np.isfinite(row.get("rstar", np.nan)) else 1.0
        res = dict(target_id=row["target_id"], status="ok", info=info, nknown=len(known), npts=int(tt.size))
        res["main"] = bls_window(tt, ff, ee, row["P_lo"], row["P_hi"], ms, rs)
        res["inv"] = bls_window(tt, 2 - ff, ee, row["P_lo"], row["P_hi"], ms, rs)
        res["secs"] = time.time() - T
        json.dump(res, open(f, "w"))
        print(row["target_id"], "SDE %.1f SNR %.1f P %.3f | inv SDE %.1f  (%.0fs)" % (res["main"]["sde"], res["main"]["snr"], res["main"]["P"], res["inv"]["sde"], res["secs"]), flush=True)
    except Exception as ex:
        json.dump(dict(target_id=row["target_id"], status="error", err=str(ex)[:300]), open(f, "w"))
        print(row["target_id"], "ERROR", str(ex)[:200], flush=True)


def init():
    global L24, EPH
    import w10_targets
    L24 = pd.read_csv(DATA / "lissauer2024.csv")
    EPH = w10_targets.known_ephemerides()


if __name__ == "__main__":
    # usage: w11_search.py MISSION SHARD NSHARD   (run NSHARD separate processes; TLS uses 2 threads each)
    mission = sys.argv[1]; shard = int(sys.argv[2]); nshard = int(sys.argv[3])
    tg = pd.read_csv(RES / "w10_targets.csv"); tg = tg[tg.mission == mission]
    tg = tg.sort_values("SNR_pea").reset_index(drop=True)  # faintest-expected first
    init()
    for i, r in tg.iterrows():
        if i % nshard == shard:
            run_one(r.to_dict())
