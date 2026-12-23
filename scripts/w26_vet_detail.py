"""W26: detailed vetting of a search candidate. Usage: w26_vet_detail.py MISSION ID P t0 dur
Prints: known TOIs/CTOIs on the star, per-sector (TESS) or per-quarter-block depth, odd/even depths,
depth at half and double period, secondary-eclipse depth at phase 0.5, and a phase-folded plot."""
import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
from lcfetch import get_lc
from lcsearch import prep, bin_lc
import w11_search as W

mission, ident = sys.argv[1], int(sys.argv[2]); P, t0, dur = map(float, sys.argv[3:6])
W.init()
if mission == "TESS":
    t_ = pd.read_csv(DATA / "exofop_toi.csv"); c_ = pd.read_csv(DATA / "exofop_ctoi.csv")
    print(t_[t_["TIC ID"] == ident][["TOI", "TFOPWG Disposition", "TESS Disposition", "Period (days)", "Depth (ppm)", "Duration (hours)", "Planet SNR", "Comments"]].to_string())
    cc = c_[c_["TIC ID"] == ident]
    print("CTOIs:", cc[["CTOI", "Period (days)", "Depth ppm", "User Disposition"]].to_string() if len(cc) else "none")
t, f, e, info = get_lc(mission, ident); print(info)
if mission == "TESS": t, f, e = bin_lc(t, f, e, 20 / 1440)
tt, ff, ee = prep(t, f, e, W.known_for(mission, ident))
sig = 1.4826 * np.median(np.abs(ff - np.median(ff)))


def depth_at(P, t0, sel=None, phase=0.0):
    ph = ((tt - t0 - phase * P + 0.5 * P) % P) - 0.5 * P
    m = np.abs(ph) < dur / 2; o = (np.abs(ph) > dur) & (np.abs(ph) < 3 * dur)
    if sel is not None: m &= sel; o &= sel
    if m.sum() < 3: return np.nan, np.nan, int(m.sum())
    return (np.median(ff[o]) - np.mean(ff[m])) * 1e6, sig / np.sqrt(m.sum()) * 1e6, int(m.sum())


print("full: depth %.0f +- %.0f ppm (n=%d)" % depth_at(P, t0))
n = np.round((tt - t0) / P)
print("odd: %.0f +- %.0f (n=%d)" % depth_at(P, t0, n % 2 == 1), " even: %.0f +- %.0f (n=%d)" % depth_at(P, t0, n % 2 == 0))
print("secondary (phase 0.5): %.0f +- %.0f (n=%d)" % depth_at(P, t0, phase=0.5))
print("at P/2 (extra events): %.0f +- %.0f" % depth_at(P / 2, t0 + P / 2)[:2], " at 2P: %.0f +- %.0f" % depth_at(2 * P, t0)[:2])
# per time block (sector-like chunks: gaps > 5 d)
br = np.where(np.diff(tt) > 5)[0]; edges = np.concatenate([[0], br + 1, [tt.size]])
for a, b in zip(edges[:-1], edges[1:]):
    sel = np.zeros(tt.size, bool); sel[a:b] = True
    d_, e_, k_ = depth_at(P, t0, sel)
    print(f"  block {tt[a]:.0f}-{tt[b-1]:.0f}: depth {d_:.0f} +- {e_:.0f} ppm (n={k_})")
# single events
ev = []
for k in np.unique(n):
    d_, e_, k_ = depth_at(P, t0, n == k)
    if k_ >= 3: ev.append((k, d_, e_))
ev = np.array(ev); top = np.sort(ev[:, 1] / ev[:, 2])[::-1][:5] if len(ev) else []
print(f"{len(ev)} events; largest single-event S/N: {np.round(top, 1)}; sum of S/N^2 share of top event: {top[0]**2/np.nansum((ev[:,1]/ev[:,2])**2):.2f}" if len(ev) else "no events")
ph = ((tt - t0 + 0.5 * P) % P) - 0.5 * P
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(ph * 24, ff, ",", alpha=0.3); bins = np.linspace(-5 * dur, 5 * dur, 60)
idx = np.digitize(ph, bins); bm = [np.mean(ff[idx == i]) if (idx == i).sum() > 3 else np.nan for i in range(1, len(bins))]
ax[0].plot(0.5 * (bins[1:] + bins[:-1]) * 24, bm, "r.-"); ax[0].set_xlim(-5 * dur * 24, 5 * dur * 24)
ax[0].set_ylim(1 - 6 * sig, 1 + 4 * sig); ax[0].set_xlabel("hours from mid-transit")
if len(ev): ax[1].errorbar(ev[:, 0], ev[:, 1], ev[:, 2], fmt="o"); ax[1].axhline(0, color="k"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("depth ppm")
fig.suptitle(f"{mission} {ident} P={P:.5f}"); fig.tight_layout()
fig.savefig(RES / f"vet_{mission}_{ident}_{P:.3f}.png", dpi=110)
