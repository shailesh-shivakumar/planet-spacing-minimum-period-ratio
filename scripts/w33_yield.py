"""W33 (steps 1 and 2): per-star detection thresholds, injection efficiency, and expected vs found yield.

Per-star threshold: for each target the 5 inverted-LC SDEs (original window + 4 displaced, results/nulls) give
mu_s, sd_s. Statistic z = (SDE - mu_s)/sd_s. Null distribution of z: leave-one-out over the 5 inverted windows of
every star. z* = smallest value with expected false alarms <= 1 over the mission's targets.
Efficiency: injection trials (results/inject) count as detected if the period is recovered and z_inj > z*.
Expected yield per gap (model of W15b, hard-core gas c = 1.5, sigma_i = 1.5 deg):
  E[k | gap observed] = mean_miss(PR, n_obs)        (number of intrinsic planets hidden in the gap)
  each hidden planet: transits with p_tr (geom.py), radius R = R_pea 10^(0.13 z), catalogue SNR = SNR_pea (R/R_pea)^2
  hidden => missed: q_m = 1 - p_tr P(SNR >= 7.1)
  expected hidden transiting sub-threshold planets = E[k] p_tr P(SNR < 7.1) / q_m
  expected detections by us = that x E[eff(SNR) | SNR < 7.1]
"""
import json, glob, numpy as np, pandas as pd
from scipy.stats import norm
from common import *
from geom import p_transit_between

tg = pd.read_csv(RES / "w10_targets.csv").set_index("target_id")
lines = []


def load(mission):
    rows = []
    for f in glob.glob(str(RES / "nulls" / f"{mission}_*.json")):
        j = json.load(open(f)); tid = j["target_id"]
        s = json.load(open(RES / "search" / f"{tid}.json"))
        if s.get("status") != "ok": continue
        nulls = np.array([s["inv"]["sde"]] + [n["sde"] for n in j["nulls"]], float); nulls = nulls[np.isfinite(nulls)]
        if nulls.size < 3: continue
        inj = json.load(open(RES / "inject" / f"{tid}.json")) if (RES / "inject" / f"{tid}.json").exists() else {"trials": []}
        rows.append(dict(target_id=tid, main=s["main"]["sde"], P=s["main"]["P"], nulls=nulls, trials=inj["trials"]))
    return rows


def zstats(rows):
    znull = []
    for r in rows:
        v = r["nulls"]
        for i in range(len(v)):
            o = np.delete(v, i); znull.append((v[i] - o.mean()) / max(o.std(ddof=1), 0.3))
        r["mu"], r["sd"] = v.mean(), max(v.std(ddof=1), 0.3)
        r["z"] = (r["main"] - r["mu"]) / r["sd"]
    return np.array(znull)


mp = (RES / "w15b_gap_prior.txt").read_text()
def table(nob):
    block = mp.split(f"sigma_i=1.5 nobs {nob}:")[1].split("sigma_i=")[0]
    out = []
    for l in block.strip().splitlines()[2:]:
        if l.strip().startswith("("):
            p = l.split(); out.append(float(p[4]))  # mean_miss
    return out[-5:]  # bins (2.2,2.5],(2.5,3],(3,4],(4,6],(6,100]
MM = {"2": table("2"), ">=3": table(">=3")}
EDGES = [2.2, 2.5, 3.0, 4.0, 6.0, 1e9]
CAL = {"Kepler": (0.83, 0.68, 0.93), "TESS": (1.04, 0.58, 1.31)}  # W35 median, IQR

for mission in ["TESS", "Kepler"]:
    rows = load(mission)
    if not rows: continue
    zn = zstats(rows); zn = zn[np.isfinite(zn)]; N = len(rows)
    zs = np.sort(zn)[::-1]
    # expected false alarms over N targets at threshold z: N * P(z_null > z)
    zstar = next((z for z in np.linspace(2, 30, 2801) if N * np.mean(zn > z) <= 1.0), np.nan)
    cand = sorted([r for r in rows if r["z"] > zstar], key=lambda r: -r["z"])
    lines.append(f"\n== {mission}: {N} targets with nulls; null z: 95% {np.percentile(zn,95):.2f}, 99% {np.percentile(zn,99):.2f}, max {zn.max():.2f}; z* (<=1 false alarm) = {zstar:.2f}")
    lines.append(f"   main z > z*: {len(cand)}: " + ", ".join(f"{r['target_id']} (z {r['z']:.1f}, SDE {r['main']:.1f}, P {r['P']:.4f})" for r in cand))
    lines.append(f"   tail counts main vs null-scaled: " + ", ".join(f"z>{t}: {sum(r['z'] > t for r in rows)} vs {N*np.mean(zn > t):.1f}" for t in [3, 4, 5, 6]))
    # efficiency
    eff = {}
    for snr in [6.0, 8.0, 10.0]:
        ok = [(tr.get("rec", False) and (tr.get("sde", 0) - r["mu"]) / r["sd"] > zstar) for r in rows for tr in r["trials"] if tr["snr"] == snr]
        eff[snr] = np.mean(ok) if ok else np.nan
    lines.append(f"   injection efficiency (recovered and z > z*): {eff}")
    xs = np.array([4.0, 6.0, 8.0, 10.0, 14.0]); ys = np.array([0.0, eff[6.0], eff[8.0], eff[10.0], 1.0])
    effn = lambda s: np.interp(s, xs, ys)
    # yield
    E = []
    for r in rows:
        g = tg.loc[r["target_id"]]
        pr = g.P_out / g.P_in
        if pr < 2.2: continue
        k = int(np.clip(np.searchsorted(EDGES, pr, side="right") - 1, 0, 4))
        Ek = MM["2" if g.n == 2 else ">=3"][k]
        Pc = np.sqrt(g.P_lo * g.P_hi)
        ms = g.mstar if np.isfinite(g.mstar) else 1.0; rs = g.rstar if np.isfinite(g.rstar) else 1.0
        ptr = p_transit_between(g.P_in, g.P_out, Pc, ms, rs, 1.5, n=100000)
        if not np.isfinite(ptr): continue
        z = np.linspace(-5, 5, 401); w = norm.pdf(z); snr = g.SNR_pea * 10 ** (0.26 * z)
        low = snr < 7.1
        p_low = np.trapezoid(w * low, z)
        qm = 1 - ptr * (1 - p_low)
        hid_tr = Ek * ptr * p_low / qm
        cal = CAL[mission]
        edet = np.trapezoid(w * low * effn(cal[0] * snr), z) / max(p_low, 1e-12)
        alt = {}
        for key, fac in (("lo", cal[1]), ("hi", cal[2])):  # IQR of our/catalogue SNR ratio (W35)
            alt[key] = hid_tr * np.trapezoid(w * low * effn(fac * snr), z) / max(p_low, 1e-12)
        E.append(dict(target_id=r["target_id"], E_hidden_transiting=hid_tr, E_det=hid_tr * edet, E_det_lo=alt["lo"], E_det_hi=alt["hi"], ptr=ptr, p_low=p_low))
    E = pd.DataFrame(E); E.to_csv(RES / f"w33_yield_{mission}.csv", index=False)
    lines.append(f"   model: expected hidden transiting sub-threshold planets {E.E_hidden_transiting.sum():.1f}; expected detections {E.E_det.sum():.2f} (our/catalogue SNR {CAL[mission][0]}; IQR bounds {E.E_det_lo.sum():.2f}-{E.E_det_hi.sum():.2f})")
print("\n".join(lines))
(RES / "w33_yield.txt").write_text("\n".join(lines))
