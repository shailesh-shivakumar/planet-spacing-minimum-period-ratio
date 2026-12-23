"""W22: injection-recovery for the targeted search (same frozen pipeline). For each target gap, inject a box
transit at a random period inside the window (log-uniform), random phase, central duration for that period,
with depth set to give SNR_inj (default 6, 8, 10) given the light curve's noise and in-transit point count.
Recovered if the top BLS peak is within 1% of P_inj (or of 2x / 0.5x). Usage: w22_inject.py MISSION SHARD NSHARD"""
import sys, json, numpy as np, pandas as pd
from common import *
from lcfetch import get_lc, LCDIR
from lcsearch import prep, bls_window, bin_lc
import w11_search as W

OUT = RES / "inject"; OUT.mkdir(exist_ok=True)
SNRS = [6.0, 8.0, 10.0]


def run_one(row, rng):
    f = OUT / f"{row['target_id']}.json"
    if f.exists(): return
    if not (LCDIR / f"{row['mission']}_{int(row['id'])}.npz").exists(): return
    t, fl, e, info = get_lc(row["mission"], row["id"])
    if row["mission"] == "TESS":
        t, fl, e = bin_lc(t, fl, e, 20 / 1440)
    known = W.known_for(row["mission"], row["id"])
    ms = row["mstar"] if np.isfinite(row["mstar"]) else 1.0
    rs = row["rstar"] if np.isfinite(row.get("rstar", np.nan)) else 1.0
    tt, ff, ee = prep(t, fl, e, known)
    sig = 1.4826 * np.median(np.abs(ff - np.median(ff)))
    out = dict(target_id=row["target_id"], trials=[])
    for snr in SNRS:
        P = np.exp(rng.uniform(np.log(row["P_lo"]), np.log(row["P_hi"])))
        t0 = tt.min() + rng.uniform(0, P)
        dur = 0.54 * (P / 365.25) ** (1 / 3) * rs / ms ** (1 / 3)
        ph = ((tt - t0 + 0.5 * P) % P) - 0.5 * P
        intr = np.abs(ph) < dur / 2
        nin = intr.sum()
        if nin < 3:
            out["trials"].append(dict(snr=snr, P=P, rec=False, note="no in-transit points")); continue
        depth = snr * sig / np.sqrt(nin)
        g = ff.copy(); g[intr] -= depth
        r = bls_window(tt, g, ee, row["P_lo"], row["P_hi"], ms, rs)
        rec = any(abs(r["P"] / (P * k) - 1) < 0.01 for k in (1, 2, 0.5))
        out["trials"].append(dict(snr=snr, P=P, depth=depth, nin=int(nin), sde=r["sde"], Pfound=r["P"], rec=bool(rec)))
    json.dump(out, open(f, "w"))
    print(row["target_id"], [(tr["snr"], tr.get("rec"), round(tr.get("sde", 0), 1)) for tr in out["trials"]], flush=True)


if __name__ == "__main__":
    mission = sys.argv[1]; shard = int(sys.argv[2]); nshard = int(sys.argv[3])
    tg = pd.read_csv(RES / "w10_targets.csv"); tg = tg[tg.mission == mission].sort_values("SNR_pea").reset_index(drop=True)
    W.init()
    rng = np.random.default_rng(1000 + shard)
    for i, r in tg.iterrows():
        if i % nshard == shard:
            try:
                run_one(r.to_dict(), rng)
            except Exception as ex:
                print(r["target_id"], "ERROR", str(ex)[:200], flush=True)
