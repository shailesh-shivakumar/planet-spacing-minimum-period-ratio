"""W18: collect search results, set the detection threshold from the inverted-light-curve SDEs, flag harmonics
of known signals, and list candidates. Usage: w18_vet.py [TESS|Kepler]"""
import sys, json, glob, numpy as np, pandas as pd
from common import *
import w10_targets

mission = sys.argv[1] if len(sys.argv) > 1 else "TESS"
tg = pd.read_csv(RES / "w10_targets.csv").set_index("target_id")
rows = []
for f in glob.glob(str(RES / "search" / f"{mission}_*.json")):
    j = json.load(open(f))
    if j.get("status") != "ok": continue
    m, v = j["main"], j["inv"]
    rows.append(dict(target_id=j["target_id"], sde=m["sde"], snr=m["snr"], P=m["P"], t0=m["t0"], dur=m["dur"],
                     depth=m["depth"], inv_sde=v["sde"], inv_snr=v["snr"]))
d = pd.DataFrame(rows).join(tg, on="target_id")
if mission == "TESS":
    eph = w10_targets.known_ephemerides(); known = {k: [p for p, _, _ in v] for k, v in eph.items()}
else:
    L = pd.read_csv(DATA / "lissauer2024.csv"); known = {k: list(g.Period[g.Period > 0]) for k, g in L.groupby("KIC")}


def harmonic(P, ks):
    for Pk in ks:
        for p in range(1, 5):
            for q in range(1, 5):
                if abs(P / (Pk * p / q) - 1) < 0.005: return f"{p}/{q} x {Pk:.4f}"
    return ""


d["harmonic_of_known"] = [harmonic(P, known.get(int(i), [])) for P, i in zip(d.P, d.id)]
inv = np.sort(d.inv_sde.values)
thr = max(inv[-1], np.percentile(inv, 99)) if len(inv) else np.nan
d["above_thr"] = d.sde > thr
d = d.sort_values("sde", ascending=False)
d.to_csv(RES / f"w18_{mission}_results.csv", index=False)
print(f"{mission}: {len(d)} searched; inverted SDE: median {np.median(inv):.2f}, 95% {np.percentile(inv, 95):.2f}, max {inv[-1]:.2f}; threshold {thr:.2f}")
print("main SDE: median %.2f; above threshold: %d (of which harmonics of known: %d)" %
      (d.sde.median(), d.above_thr.sum(), (d.above_thr & (d.harmonic_of_known != "")).sum()))
pd.set_option("display.width", 250)
print(d[d.sde > thr - 1.5][["target_id", "sde", "snr", "P", "depth", "inv_sde", "P_in", "P_out", "R_pea", "SNR_pea", "harmonic_of_known"]].round(4).to_string())
