"""W31 (step 2): per-star false-alarm calibration. For each target, run the frozen BLS search on the INVERTED
light curve in K=4 extra windows of the same log-width (displaced, inside the mission's period range), giving with
the original inverted window 5 per-star null SDEs. Results -> results/nulls/<target>.json (resumable).
Usage: w31_star_nulls.py MISSION SHARD NSHARD"""
import sys, json, numpy as np, pandas as pd
from common import *
from lcfetch import get_lc, LCDIR
from lcsearch import prep, bls_window, bin_lc
import w11_search as W

OUT = RES / "nulls"; OUT.mkdir(exist_ok=True)
RANGE = {"Kepler": (0.5, 300.0), "TESS": (0.3, 60.0)}


def windows(lo, hi, mission, k=4, seed=0):
    rng = np.random.default_rng(seed)
    L = np.log(hi / lo); a, b = np.log(RANGE[mission][0]), np.log(RANGE[mission][1]) - L
    out = []
    for _ in range(200):
        if len(out) == k: break
        x = rng.uniform(a, b)
        if abs(x - np.log(lo)) > 0.3 * L:  # not the same window
            out.append((float(np.exp(x)), float(np.exp(x + L))))
    return out


def run_one(row):
    f = OUT / f"{row['target_id']}.json"
    if f.exists() or not (LCDIR / f"{row['mission']}_{int(row['id'])}.npz").exists(): return
    t, fl, e, _ = get_lc(row["mission"], row["id"])
    if row["mission"] == "TESS": t, fl, e = bin_lc(t, fl, e, 20 / 1440)
    tt, ff, ee = prep(t, fl, e, W.known_for(row["mission"], row["id"]))
    ms = row["mstar"] if np.isfinite(row["mstar"]) else 1.0
    rs = row["rstar"] if np.isfinite(row.get("rstar", np.nan)) else 1.0
    res = dict(target_id=row["target_id"], nulls=[])
    for lo, hi in windows(row["P_lo"], row["P_hi"], row["mission"], seed=int(row["id"]) % 100000):
        r = bls_window(tt, 2 - ff, ee, lo, hi, ms, rs)
        res["nulls"].append(dict(lo=lo, hi=hi, sde=r["sde"], P=r["P"]))
    json.dump(res, open(f, "w"))
    print(row["target_id"], [round(n["sde"], 1) for n in res["nulls"]], flush=True)


if __name__ == "__main__":
    mission = sys.argv[1]; shard = int(sys.argv[2]); nshard = int(sys.argv[3])
    tg = pd.read_csv(RES / "w10_targets.csv"); tg = tg[tg.mission == mission].reset_index(drop=True)
    W.init()
    for i, r in tg.iterrows():
        if i % nshard == shard:
            try:
                run_one(r.to_dict())
            except Exception as ex:
                print(r["target_id"], "ERROR", str(ex)[:200], flush=True)
